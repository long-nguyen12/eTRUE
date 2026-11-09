
from urllib.parse import urlsplit

from pillars.location import location_candidate_is_plausible
from stages import MODELS
from stages.location_extraction import (
    clean_location,
    extract_candidates,
)
from stages.runner import each_record, run_records
from utils.evidence import add_evidence, add_field_evidence, remove_evidence_type
from utils.files import trim
from utils.model_output import free_model_memory


def build_sources(record, extra):
    data = record["data"]
    motivation = extra["motivation"]
    video = extra["normalized_video_information"]
    # Records created on the website have no TRUE source file.
    source_file = extra.get("source_file") or record["path"].as_posix()
    sources = []

    def add(category, text, source, known=(), support_group=None):
        text = str(text or "").strip()
        if text or known:
            sources.append(
                {
                    "category": category,
                    "text": text,
                    "source": str(source or ""),
                    "known": known,
                    "support_group": support_group or category,
                }
            )

    add("claim", data.get("claim"), source_file, support_group="claim")
    add(
        "platform",
        motivation.get("original_caption"),
        video.get("video_url"),
        support_group="current_video",
    )
    add(
        "platform",
        motivation.get("original_description"),
        video.get("video_url"),
        support_group="current_video",
    )
    add(
        "transcript",
        video.get("video_transcript"),
        source_file,
        support_group="current_video",
    )
    add(
        "fact_check",
        trim(data.get("content"), 12000),
        data.get("url"),
        support_group="fact_check",
    )
    for evidence in extra.get("evidence") or []:
        if evidence.get("type") == "fact_check_evidence":
            add(
                "fact_check",
                evidence.get("observation"),
                evidence.get("source"),
                support_group="fact_check",
            )

    search = (extra.get("stage_results") or {}).get("search") or {}
    retrieved_pages = list(search.get("results") or [])
    retrieved_pages += list((search.get("image_search") or {}).get("pages") or [])
    known_urls = [data.get("url"), video.get("video_url")]
    known_urls += [
        evidence.get("source")
        for evidence in extra.get("evidence") or []
        if evidence.get("type") == "fact_check_evidence"
    ]
    seen_pages = {
        str(url).rstrip("/").casefold() for url in known_urls if url
    }
    for page in retrieved_pages:
        page_url = page.get("canonical_url") or page.get("final_url") or page.get("url")
        page_key = str(page_url or "").rstrip("/").casefold()
        if not page_url or page_key in seen_pages:
            continue
        seen_pages.add(page_key)
        page_text = " ".join(
            str(page.get(field) or "")
            for field in ("title", "description", "context_excerpt")
        )
        try:
            hostname = urlsplit(page_url).hostname or page_url
        except ValueError:
            hostname = page_url
        add(
            "retrieved_page",
            trim(page_text, 2000),
            page_url,
            support_group="retrieved:" + hostname.casefold(),
        )

    vision = (extra.get("stage_results") or {}).get("vision") or {}
    if vision.get("status") == "ok":
        visual_text = "\n".join(
            str(item)
            for field in ("ocr_text", "landmarks", "signs_and_logos")
            for item in vision.get(field) or []
        )
        add(
            "vision",
            visual_text,
            next(iter(vision.get("frames") or []), record["path"].as_posix()),
            vision.get("candidate_locations") or [],
            support_group="vision",
        )
    return sources


def choose_claimed_location(candidates):
    names = [
        candidate["name"]
        for candidate in candidates
        if "claim" in candidate.get("event_sources", candidate.get("sources", []))
    ]
    return names[0] if len(names) == 1 else None


def choose_verified_location(candidates):
    eligible = []
    for candidate in candidates:
        groups = candidate.get("event_support_groups")
        if groups is None:
            groups = candidate.get("event_sources", candidate.get("sources", []))
        support = len(set(groups) - {"claim"})
        if support >= 2:
            eligible.append((support, candidate["name"]))
    if not eligible:
        return None
    best = max(support for support, _ in eligible)
    winners = [name for support, name in eligible if support == best]
    return winners[0] if len(winners) == 1 else None


def _stronger_existing_value(extra, field, value, stage_evidence_ids):
    if not value or not location_candidate_is_plausible(value):
        return False
    path = "location." + field
    linked = set((extra.get("field_evidence") or {}).get(path) or [])
    if linked - stage_evidence_ids:
        return True
    if (extra.get("review") or {}).get("status") not in {None, "not_started", "automated"}:
        return True
    return False


def _candidate_evidence_id(evidence_ids, value):
    key = clean_location(value).casefold()
    return next(
        (evidence_id for name, evidence_id in evidence_ids.items() if name.casefold() == key),
        None,
    )


def apply_candidates(extra, result):
    location = extra["location"]
    old_result = (extra.get("stage_results") or {}).get("location") or {}
    stage_evidence_ids = {
        evidence["id"]
        for evidence in extra.get("evidence") or []
        if evidence.get("type") == "location_text_candidate"
    }
    prior_claimed = location.get("claimed_location")
    prior_verified = location.get("verified_location")
    prior_coordinates = location.get("verified_coordinates")
    prior_mismatch = location.get("location_mismatch_type")
    preserve_claimed = _stronger_existing_value(
        extra, "claimed_location", prior_claimed, stage_evidence_ids
    )
    preserve_verified = _stronger_existing_value(
        extra, "verified_location", prior_verified, stage_evidence_ids
    )

    old_generated = {
        clean_location(candidate.get("name")).casefold()
        for candidate in old_result.get("candidates") or []
        if candidate.get("name")
    }
    upstream_candidates = []
    for value in location.get("candidate_locations") or []:
        if isinstance(value, dict):
            value = value.get("name") or value.get("location") or value.get("value")
        name = clean_location(value)
        if (
            location_candidate_is_plausible(name)
            and name.casefold() not in old_generated
            and name.casefold() not in {item.casefold() for item in upstream_candidates}
        ):
            upstream_candidates.append(name)

    remove_evidence_type(extra, "location_text_candidate")

    candidates = result.get("candidates") or []
    evidence_ids = {}
    for candidate in candidates:
        evidence_ids[candidate["name"]] = add_evidence(
            extra,
            "location_text_candidate",
            candidate["evidence"][0]["source"] if candidate["evidence"] else "",
            "Supported by: " + ", ".join(candidate["sources"]),
            evidence_categories=candidate["sources"],
            event_evidence_categories=candidate.get("event_sources") or [],
            mentions=candidate["evidence"],
            model=result.get("model"),
        )

    extracted_names = [candidate["name"] for candidate in candidates]
    merged_candidates = list(extracted_names)
    for name in upstream_candidates:
        if name.casefold() not in {item.casefold() for item in merged_candidates}:
            merged_candidates.append(name)

    selected_claimed = choose_claimed_location(candidates)
    selected_verified = choose_verified_location(candidates)
    claimed = prior_claimed if preserve_claimed else selected_claimed
    verified = prior_verified if preserve_verified else selected_verified
    for name in (claimed, verified):
        if name and name.casefold() not in {item.casefold() for item in merged_candidates}:
            merged_candidates.append(name)

    inputs_unchanged = (
        clean_location(prior_claimed).casefold() == clean_location(claimed).casefold()
        and clean_location(prior_verified).casefold() == clean_location(verified).casefold()
    )
    mismatch = prior_mismatch if inputs_unchanged else None
    if (
        claimed
        and verified
        and clean_location(claimed).casefold() == clean_location(verified).casefold()
    ):
        mismatch = "same"
    location.update(
        {
            "claimed_location": claimed,
            "candidate_locations": merged_candidates,
            "verified_location": verified,
            "verified_coordinates": prior_coordinates if inputs_unchanged else None,
            "location_mismatch_type": mismatch,
        }
    )

    if evidence_ids:
        add_field_evidence(
            extra, "location.candidate_locations", list(evidence_ids.values())
        )
    for field, value, selected in (
        ("claimed_location", claimed, selected_claimed if not preserve_claimed else None),
        ("verified_location", verified, selected_verified if not preserve_verified else None),
    ):
        evidence_id = _candidate_evidence_id(evidence_ids, selected)
        if value and evidence_id:
            add_field_evidence(
                extra, "location." + field, [evidence_id]
            )
    if mismatch == "same" and not inputs_unchanged:
        matching_ids = [
            evidence_id
            for value in (selected_claimed, selected_verified)
            if (evidence_id := _candidate_evidence_id(evidence_ids, value))
        ]
        if matching_ids:
            add_field_evidence(
                extra,
                "location.location_mismatch_type",
                list(dict.fromkeys(matching_ids)),
            )


def load_recognizer():
    import torch
    from transformers import pipeline

    return pipeline(
        "token-classification",
        model=MODELS["location"],
        aggregation_strategy="simple",
        device=0 if torch.cuda.is_available() else -1,
    )


def run(records, output, *, resume=False):
    recognizer = None

    def process_one(record, extra):
        nonlocal recognizer
        if recognizer is None:
            recognizer = load_recognizer()
        result = {
            "status": "ok",
            "model": MODELS["location"],
            "candidates": extract_candidates(build_sources(record, extra), recognizer),
        }
        apply_candidates(extra, result)
        extra.setdefault("stage_results", {})["location"] = result

    try:
        return run_records("location", records, output, each_record(process_one), resume=resume)
    finally:
        recognizer = None
        free_model_memory()
