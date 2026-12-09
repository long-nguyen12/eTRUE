import argparse
import time
from collections import Counter, defaultdict
from pathlib import Path

from utils.files import now, write_json
from utils.records import (
    canonical_video_key,
    load_records,
    normalize_date,
    normalize_platform,
    read_ids,
)
from utils.schema import empty_verification
from utils.timing import log_run, track_emissions


def make_sidecar(record, source):
    data = record["data"]
    video = data.get("video_information") or {}
    transcript = video.get("video_transcript")
    has_transcript = bool(str(transcript or "").strip())

    return {
        "claim_id": record["claim_id"],
        "rating": data.get("rating"),
        "source_file": record["path"].relative_to(source).as_posix(),
        "legacy_split": record["split"],
        "normalized_video_information": {
            "platform": normalize_platform(video.get("platform")),
            "video_date": normalize_date(video.get("video_date")),
            "video_url": video.get("video_url"),
            "video_transcript": transcript if has_transcript else None,
            "transcript_status": "available" if has_transcript else "missing",
        },
        "claim_components": [
            {
                "id": "claim_1",
                "text": data.get("claim"),
            }
        ],
        **empty_verification(),
        "evidence": [],
        "field_evidence": {},
        "review": {
            "status": "not_started",
            "reviewer": None,
            "reviewed_at": None,
            "notes": None,
        },
    }


def count_existing_evidence(data):
    evidences = data.get("evidences") or {}
    count = int(evidences.get("num_of_evidence") or 0)
    referenced = 0
    for number in range(1, count + 1):
        evidence = evidences.get("evidence" + str(number))
        if isinstance(evidence, list) and len(evidence) > 1 and evidence[1]:
            referenced += 1
    return count, referenced


def make_report(records, split_by_id, group_by_id):
    ratings = Counter()
    platforms = Counter()
    dates_missing = 0
    dates_invalid = 0
    transcripts_missing = 0
    samples_without_evidence = 0
    evidence_items = 0
    referenced_evidence_items = 0
    empty_relationships = 0
    id_lengths = Counter()
    split_ratings = defaultdict(Counter)
    groups = defaultdict(list)

    for record in records:
        claim_id = record["claim_id"]
        data = record["data"]
        video = data.get("video_information") or {}
        rating = str(data.get("rating") or "unknown")
        platform = normalize_platform(video.get("platform"))
        raw_date = video.get("video_date")
        evidence_count, referenced_count = count_existing_evidence(data)

        ratings[rating] += 1
        platforms[platform] += 1
        id_lengths[str(len(claim_id))] += 1
        split_ratings[split_by_id[claim_id]][rating] += 1
        groups[group_by_id[claim_id]].append(claim_id)
        evidence_items += evidence_count
        referenced_evidence_items += referenced_count

        if raw_date is None or str(raw_date).strip() == "":
            dates_missing += 1
        elif normalize_date(raw_date) is None:
            dates_invalid += 1
        if not str(video.get("video_transcript") or "").strip():
            transcripts_missing += 1
        if evidence_count == 0:
            samples_without_evidence += 1
        if not data.get("relationship_with_evidence"):
            empty_relationships += 1

    duplicate_groups = [ids for ids in groups.values() if len(ids) > 1]
    split_counts = Counter(split_by_id.values())

    return {
        "samples": len(records),
        "ratings": dict(sorted(ratings.items())),
        "normalized_platforms": dict(sorted(platforms.items())),
        "id_length_distribution": dict(sorted(id_lengths.items(), key=lambda item: int(item[0]))),
        "missing_transcripts": transcripts_missing,
        "missing_video_dates": dates_missing,
        "invalid_video_dates": dates_invalid,
        "samples_without_evidence": samples_without_evidence,
        "evidence_items": evidence_items,
        "referenced_evidence_items": referenced_evidence_items,
        "empty_evidence_relationships": empty_relationships,
        "split_counts": dict(sorted(split_counts.items())),
        "split_ratings": {
            split: dict(sorted(counts.items())) for split, counts in sorted(split_ratings.items())
        },
        "url_duplicate_groups": len(duplicate_groups),
        "samples_in_url_duplicate_groups": sum(len(ids) for ids in duplicate_groups),
        "largest_url_duplicate_group": max((len(ids) for ids in duplicate_groups), default=1),
        "split_grouping": "original TRUE Dataset splits",
    }


def write_splits(output, split_by_id):
    split_dir = output / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train_val", "test"):
        ids = sorted(claim_id for claim_id, name in split_by_id.items() if name == split)
        (split_dir / (split + ".txt")).write_text("\n".join(ids) + "\n", encoding="utf-8")
    for split in ("train", "validation"):
        (split_dir / (split + ".txt")).unlink(missing_ok=True)


def check_output(records, output, split_by_id):
    expected_ids = {record["claim_id"] for record in records}
    annotation_dir = output / "annotations"
    actual_ids = {path.stem for path in annotation_dir.glob("*.json")}
    errors = []

    if actual_ids != expected_ids:
        errors.append("Generated annotation IDs do not match source IDs")

    listed_ids = []
    for split in ("train_val", "test"):
        path = output / "splits" / (split + ".txt")
        ids = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        listed_ids.extend(ids)
        if any(split_by_id.get(claim_id) != split for claim_id in ids):
            errors.append("Incorrect ID in " + path.name)
    if len(listed_ids) != len(set(listed_ids)) or set(listed_ids) != expected_ids:
        errors.append("Split files must contain every ID exactly once")

    if errors:
        raise ValueError("; ".join(errors))


def build(source, output, reset_annotations=False, ids_file=None):
    records = load_records(source)
    source_records = len(records)
    if ids_file is not None:
        wanted = read_ids(ids_file)
        known = {record["claim_id"] for record in records}
        unknown = [claim_id for claim_id in wanted if claim_id not in known]
        if unknown:
            raise ValueError(
                f"{len(unknown)} IDs in {ids_file} are not in {source}, e.g. {unknown[:5]}"
            )
        wanted = set(wanted)
        records = [record for record in records if record["claim_id"] in wanted]
    annotation_dir = output / "annotations"
    annotation_dir.mkdir(parents=True, exist_ok=True)

    group_by_id = {}
    split_by_id = {}
    for record in records:
        video = record["data"].get("video_information") or {}
        group = canonical_video_key(video.get("video_url"), record["claim_id"])
        group_by_id[record["claim_id"]] = group
        split_by_id[record["claim_id"]] = record["split"]
        annotation_path = annotation_dir / (record["claim_id"] + ".json")
        if reset_annotations or not annotation_path.exists():
            write_json(annotation_path, make_sidecar(record, source))

    write_splits(output, split_by_id)
    report = make_report(records, split_by_id, group_by_id)
    report["selection"] = {
        "ids_file": str(ids_file) if ids_file is not None else None,
        "source_records": source_records,
        "selected_records": len(records),
    }
    write_json(output / "build_report.json", report)
    check_output(records, output, split_by_id)
    return report


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/TRUE_Dataset"))
    parser.add_argument("--output", type=Path, default=Path("data/eTRUE"))
    parser.add_argument("--reset-annotations", action="store_true")
    parser.add_argument(
        "--ids",
        type=Path,
        help="Only these claim IDs (one per line), e.g. data/eTRUE_filtered/kept_ids.txt",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    started_at, clock, status = now(), time.monotonic(), "error"
    emissions = {}
    report = None
    try:
        with track_emissions(args.output, "build") as emissions:
            report = build(
                args.source,
                args.output,
                args.reset_annotations,
                args.ids,
            )
            status = "ok"
    finally:
        log_run(
            args.output, "build", started_at=started_at, wall_seconds=time.monotonic() - clock,
            status=status, records=report["samples"] if report else 0,
            reset_annotations=args.reset_annotations,
            ids_file=str(args.ids) if args.ids else None,
            **emissions,
        )
    counts = report["split_counts"]
    print("Built {0} sidecars: {1} train_val, {2} test".format(
        report["samples"], counts.get("train_val", 0), counts.get("test", 0)
    ))
    print("Audit report: " + str(args.output / "build_report.json"))


if __name__ == "__main__":
    main()
