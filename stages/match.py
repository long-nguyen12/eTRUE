import logging
import time

from stages import MODELS
from stages.clip import embed_keyframes
from stages.runner import each_record, pending_records, run_records
from utils.evidence import add_evidence, add_field_evidence, remove_evidence_type
from utils.files import trim
from utils.records import frame_paths, normalize_date

log = logging.getLogger("etrue")

FRAME_SIMILARITY = 0.90
HASH_DISTANCE = 12
MIN_COVERAGE = 0.25
CANDIDATES = 20
MAX_MATCHES = 5


def hamming_matrix(first, second):
    """Pairwise bit distances between two lists of 64-bit hashes."""
    import numpy as np

    xor = np.asarray(first, dtype=np.uint64)[:, None] ^ np.asarray(second, dtype=np.uint64)[None, :]
    bits = np.unpackbits(xor.view(np.uint8), axis=-1)
    return bits.reshape(*xor.shape, 64).sum(axis=-1)


def _normalized_frames(item):
    import numpy as np

    embeddings = np.asarray(item["embeddings"], dtype="float32")
    if not len(embeddings) or len(item["frames"]) != len(embeddings):
        return None
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= np.finfo("float32").eps).any():
        return None
    return embeddings / norms


def find_matches(index, available, frames, names, hashes, record_by_id, similarities, threshold):
    import numpy as np

    claim_id = available[index]
    candidate_count = min(CANDIDATES, len(available) - 1)
    candidate_indexes = np.argpartition(-similarities[index], candidate_count)[:candidate_count]
    matches = []
    for candidate_index in candidate_indexes:
        other_id = available[int(candidate_index)]
        pair_scores = frames[claim_id] @ frames[other_id].T
        maximum = float(pair_scores.max())
        coverage = min(
            float((pair_scores.max(axis=1) >= FRAME_SIMILARITY).mean()),
            float((pair_scores.max(axis=0) >= FRAME_SIMILARITY).mean()),
        )
        if maximum < threshold or coverage < MIN_COVERAGE:
            continue
        distances = hamming_matrix(hashes[claim_id], hashes[other_id])
        best_hash_distance = int(distances.min())
        hash_coverage = min(
            float((distances.min(axis=1) <= HASH_DISTANCE).mean()),
            float((distances.min(axis=0) <= HASH_DISTANCE).mean()),
        )
        if best_hash_distance > HASH_DISTANCE or hash_coverage < MIN_COVERAGE:
            continue
        other_video = record_by_id[other_id]["data"].get("video_information") or {}
        matching_frames = []
        for current_index, scores in enumerate(pair_scores):
            other_index = int(scores.argmax())
            score = float(scores[other_index])
            if score >= FRAME_SIMILARITY:
                matching_frames.append(
                    {
                        "current": names[claim_id][current_index],
                        "candidate": names[other_id][other_index],
                        "similarity": round(min(score, 1.0), 4),
                    }
                )
        matches.append(
            {
                "claim_id": other_id,
                "url": other_video.get("video_url"),
                "date": normalize_date(other_video.get("video_date")),
                "similarity": round(min(maximum, 1.0), 4),
                "frame_coverage": round(coverage, 4),
                "perceptual_distance": best_hash_distance,
                "perceptual_coverage": round(hash_coverage, 4),
                "matching_frames": matching_frames,
            }
        )
    matches.sort(key=lambda item: (-item["similarity"], -item["frame_coverage"]))
    return matches[:MAX_MATCHES]


def apply_matches(extra, claim_id, matches, record_by_id, source):
    remove_evidence_type(extra, "local_visual_match")
    provenance = extra["provenance"]
    current_video = record_by_id[claim_id]["data"].get("video_information") or {}
    provenance["provenance_status"] = "unknown"
    provenance["earliest_known_url"] = current_video.get("video_url")
    provenance["earliest_known_date"] = normalize_date(current_video.get("video_date"))
    provenance["previous_context_summary"] = None
    provenance["near_duplicate_matches"] = matches
    evidence_ids = []
    for match in matches:
        evidence_ids.append(
            add_evidence(
                extra,
                "local_visual_match",
                record_by_id[claim_id]["path"].relative_to(source).as_posix(),
                "Keyframes match local claim {0} (similarity {1}, coverage {2}).".format(
                    match["claim_id"], match["similarity"], match["frame_coverage"]
                ),
                model=MODELS["clip"],
                details=match,
            )
        )
    if evidence_ids:
        add_field_evidence(
            extra,
            "provenance.near_duplicate_matches",
            evidence_ids,
        )

    current_date = extra["date"].get("video_upload_date")
    dated = [
        {
            "claim_id": claim_id,
            "date": current_date,
            "url": extra["normalized_video_information"].get("video_url"),
        }
    ] + [match for match in matches if match.get("date")]
    dated = [item for item in dated if item.get("date")]
    if dated:
        earliest = min(dated, key=lambda item: item["date"])
        provenance["earliest_known_url"] = earliest.get("url")
        provenance["earliest_known_date"] = earliest.get("date")
        if (
            earliest["claim_id"] != claim_id
            and current_date
            and earliest["date"] < current_date
        ):
            provenance["provenance_status"] = "earlier version found"
            date_fields = extra["date"]
            online_dates = [
                value
                for value in (
                    date_fields.get("earliest_online_date"),
                    earliest.get("date"),
                )
                if value
            ]
            if online_dates:
                date_fields["earliest_online_date"] = min(online_dates)
            earlier = record_by_id[earliest["claim_id"]]["data"].get("video_information") or {}
            context = " - ".join(
                value
                for value in [
                    earlier.get("video_headline"),
                    trim(earlier.get("video_description"), 500),
                ]
                if value
            )
            provenance["previous_context_summary"] = context or None
            for field in (
                "provenance.provenance_status",
                "provenance.earliest_known_url",
                "provenance.earliest_known_date",
                "provenance.previous_context_summary",
                "date.earliest_online_date",
            ):
                add_field_evidence(extra, field, evidence_ids)
    extra.setdefault("stage_results", {})["local_visual_matching"] = {"match_count": len(matches)}


def run(records, source, output, threshold=0.95, *, resume=False):
    import numpy as np

    pending = None
    if resume:
        # Only records with keyframes ever get a match result, so only they can be pending.
        with_frames = [record for record in records if frame_paths(source, record)]
        pending = pending_records("match", with_frames, output, resume)
        if not pending:
            # Rewriting finished results would also mark every later stage stale.
            log.info("match: all records with keyframes are already matched; CLIP is not run")
            return {"processed": 0, "failed": 0}

    started = time.monotonic()
    # Every record is embedded even on resume: pending records are compared against all others.
    clip_results = embed_keyframes(records, source)
    available, frames, names, hashes = [], {}, {}, {}
    for record in records:
        item = clip_results.get(record["claim_id"])
        normalized = _normalized_frames(item) if item else None
        if normalized is None:
            continue
        claim_id = record["claim_id"]
        available.append(claim_id)
        frames[claim_id] = normalized
        names[claim_id] = [str(value) for value in item["frames"]]
        hashes[claim_id] = item["hashes"]

    if len(available) < 2:
        log.info("match skipped: fewer than two CLIP records")
        return
    record_by_id = {record["claim_id"]: record for record in records}
    position = {claim_id: index for index, claim_id in enumerate(available)}
    means = np.stack([frames[claim_id].mean(axis=0) for claim_id in available])
    means /= np.maximum(np.linalg.norm(means, axis=1, keepdims=True), np.finfo("float32").eps)
    similarities = means @ means.T
    np.fill_diagonal(similarities, -1)

    def process_one(record, extra):
        claim_id = record["claim_id"]
        matches = find_matches(
            position[claim_id], available, frames, names, hashes, record_by_id, similarities, threshold
        )
        apply_matches(extra, claim_id, matches, record_by_id, source)

    if pending is not None:
        pending = [item for item in pending if item[0]["claim_id"] in position]
    return run_records(
        "match", [record_by_id[claim_id] for claim_id in available], output, each_record(process_one),
        pending=pending,
        # CLIP embedding and the similarity matrix are computed once for all records.
        shared_seconds=time.monotonic() - started,
    )
