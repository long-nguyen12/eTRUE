import json
import re
from copy import deepcopy

from pillars.date import _parse_date_value, apply_date_rules, date_is_grounded
from pillars.location import apply_location_rules, location_candidate_is_plausible
from pillars.motivation import apply_motivation_rules
from pillars.provenance import apply_provenance_rules, previous_context_is_useful
from pillars.source import apply_source_rules, is_reputable_url, source_name_is_grounded
from stages import MODELS
from stages.runner import run_records
from stages.text import parse_job_output
from stages.text_prompts import ARTICLE_PROMPT, COMMON_RULES
from stages.text_validation import TEXT_BOOLEAN_FIELDS, TEXT_ENUM_FIELDS
from utils.evidence import add_field_evidence, build_evidence, prune_unlinked_evidence, store_evidence
from utils.json_ld import public_http_url
from utils.schema import VERIFICATION_DEFAULTS
from utils.text import text_value_is_grounded

ARTICLE_FIELDS = {
    pillar + "." + field: (pillar, field)
    for pillar, fields in VERIFICATION_DEFAULTS.items()
    for field in fields
    if field
    not in {
        "near_duplicate_matches",
        "visual_location_clues",
        "verified_coordinates",
        "claimed_framing",
    }
}

# Source budget per record: the fact-check article plus a few reputable pages.
MAX_REPUTABLE_PAGES = 3
MAX_CHUNKS = {"fact_check_article": 3, "reputable_page": 2}
CHUNK_CHARACTERS = 6000
CHUNK_OVERLAP = 300
MAX_INPUT_TOKENS = 6144
MAX_NEW_TOKENS = 1024


def is_missing(value):
    return (
        value is None
        or value == []
        or (isinstance(value, str) and value.strip().casefold() in {"", "unknown"})
    )


def article_documents(record, extra):
    """Return the fact-check article and article text from reputable retrieved pages."""
    data = record["data"]
    documents = [
        {
            "kind": "fact_check_article",
            "source": data.get("url") or str(record.get("path", "dataset")),
            "text": data.get("content"),
        }
    ]
    search = (extra.get("stage_results") or {}).get("search") or {}
    pages = list(search.get("results") or [])
    pages += (search.get("image_search") or {}).get("pages") or []
    for page in pages:
        source = page.get("canonical_url") or page.get("url")
        if is_reputable_url(source) or is_reputable_url(page.get("url")):
            documents.append(
                {"kind": "reputable_page", "source": source, "text": page.get("article_text")}
            )

    selected, seen, pages_used = [], set(), 0
    for document in documents:
        text = document["text"]
        key = str(document["source"] or "").rstrip("/").casefold()
        if not key or key in seen or not isinstance(text, str) or not text.strip():
            continue
        if document["kind"] == "reputable_page":
            if pages_used >= MAX_REPUTABLE_PAGES:
                continue
            pages_used += 1
        seen.add(key)
        selected.append({**document, "text": text.strip()})
    return selected


def article_chunks(text, maximum):
    step = CHUNK_CHARACTERS - CHUNK_OVERLAP
    for number, start in enumerate(range(0, len(text), step)):
        if number >= maximum:
            break
        yield text[start : start + CHUNK_CHARACTERS]
        if start + CHUNK_CHARACTERS >= len(text):
            break


def missing_fields(extra):
    return [
        path
        for path, (pillar, field) in ARTICLE_FIELDS.items()
        if is_missing(extra[pillar][field])
    ]


def _grounded_value(field, value, quote, claimed_framing):
    if field in TEXT_BOOLEAN_FIELDS:
        return value if isinstance(value, bool) else None
    if field in TEXT_ENUM_FIELDS:
        return (
            value
            if isinstance(value, str) and value in TEXT_ENUM_FIELDS[field]
            else None
        )
    if field == "candidate_locations":
        if not isinstance(value, list):
            return None
        return list(
            dict.fromkeys(
                place.strip()
                for place in value
                if isinstance(place, str)
                and location_candidate_is_plausible(place)
                and text_value_is_grounded(place, quote)
            )
        )
    if not isinstance(value, str) or is_missing(value):
        return None
    value = value.strip()
    if field in {"uploader_name", "original_source_name"}:
        valid = source_name_is_grounded(value, quote)
    elif field.endswith("_date"):
        valid = date_is_grounded(value, quote)
    elif field in {"uploader_profile", "earliest_known_url"}:
        urls = [
            url.rstrip(".,;:!?)]}")
            for url in re.findall(r'https?://[^\s<>"\']+', quote)
        ]
        valid = public_http_url(value) and value in urls
    elif field == "previous_context_summary":
        valid = text_value_is_grounded(value, quote) and previous_context_is_useful(
            value,
            claimed_framing,
            quote,
        )
    else:
        valid = text_value_is_grounded(value, quote)
    return value if valid else None


def _same_value(field, left, right):
    if field.endswith("_date"):
        left_date, right_date = _parse_date_value(left), _parse_date_value(right)
        if left_date and right_date:
            return left_date.normalized == right_date.normalized
    return left == right


def _apply_rules(verification, quotes):
    context = verification["motivation"].get("original_context_category")
    candidate = {**verification, "field_evidence": {}}
    apply_source_rules(candidate, quotes, None, [])
    apply_provenance_rules(verification)
    apply_date_rules(verification)
    apply_location_rules(candidate, "", [])
    apply_motivation_rules(verification, None)
    if is_missing(context):
        verification["motivation"]["context_mismatch_type"] = None


def fill_from_article(extra, analysis, evidence):
    if not isinstance(analysis, dict):
        return {}
    original = {pillar: extra[pillar] for pillar in VERIFICATION_DEFAULTS}
    proposed = {}
    observation = " ".join(evidence["observation"].split())
    for path, (pillar, field) in ARTICLE_FIELDS.items():
        if not is_missing(extra[pillar][field]):
            continue
        item = analysis.get(path)
        if not isinstance(item, dict) or not isinstance(item.get("quote"), str):
            continue
        quote = " ".join(item["quote"].split())
        if len(quote) < 8 or quote not in observation:
            continue
        value = _grounded_value(
            field,
            item.get("value"),
            quote,
            original["motivation"].get("claimed_framing"),
        )
        if is_missing(value):
            continue
        if field in {"earliest_known_url", "uploader_profile"} and (
            value.rstrip("/") == evidence["source"].rstrip("/")
        ):
            continue
        proposed[path] = {
            "value": value,
            "quote": item["quote"].strip(),
            "evidence_id": evidence["id"],
        }

    baseline = deepcopy(original)
    _apply_rules(baseline, "")

    while proposed:
        verification = deepcopy(original)
        for path, item in proposed.items():
            pillar, field = ARTICLE_FIELDS[path]
            verification[pillar][field] = item["value"]
        quotes = "\n".join(item["quote"] for item in proposed.values())
        _apply_rules(verification, quotes)

        conflicting = {
            pillar
            for pillar, values in original.items()
            for field, value in values.items()
            if not is_missing(value)
            and not _same_value(field, value, verification[pillar][field])
            and not _same_value(
                field, baseline[pillar][field], verification[pillar][field]
            )
        }
        rejected = []
        for path, item in proposed.items():
            pillar, field = ARTICLE_FIELDS[path]
            value = verification[pillar][field]
            if (
                pillar in conflicting
                or is_missing(value)
                or not _same_value(field, value, item["value"])
            ):
                rejected.append(path)
            else:
                item["value"] = value
        if not rejected:
            break
        for path in rejected:
            del proposed[path]

    accepted = {}
    for path, item in proposed.items():
        pillar, field = ARTICLE_FIELDS[path]
        extra[pillar][field] = item["value"]
        add_field_evidence(extra, path, [evidence["id"]])
        accepted[path] = item
    return accepted


def _retained_fields(extra):
    previous = (extra.get("stage_results") or {}).get("factcheck") or {}
    return {
        path: item
        for path, item in (previous.get("accepted_fields") or {}).items()
        if path in ARTICLE_FIELDS
        and extra[ARTICLE_FIELDS[path][0]][ARTICLE_FIELDS[path][1]] == item["value"]
        and item["evidence_id"] in (extra.get("field_evidence") or {}).get(path, [])
    }


def passage_requests(record, extra):
    """Build (evidence, job, context) per passage; every passage asks for the fields missing now."""
    missing = missing_fields(extra)
    if not missing:
        return []
    allowed = {
        path: sorted(TEXT_ENUM_FIELDS[ARTICLE_FIELDS[path][1]])
        for path in missing
        if ARTICLE_FIELDS[path][1] in TEXT_ENUM_FIELDS
    }
    job = {
        "name": "factcheck",
        "fields": tuple(missing),
        "max_new_tokens": MAX_NEW_TOKENS,
        "instructions": ARTICLE_PROMPT
        + "\nAllowed categories:\n"
        + json.dumps(allowed, ensure_ascii=False),
    }
    existing = {
        path: extra[pillar][field]
        for path, (pillar, field) in ARTICLE_FIELDS.items()
        if not is_missing(extra[pillar][field])
    }
    requests = []
    for document in article_documents(record, extra):
        for chunk in article_chunks(document["text"], MAX_CHUNKS[document["kind"]]):
            evidence = build_evidence("article_passage", document["source"], chunk)
            context = json.dumps(
                {
                    "claim": record["data"].get("claim"),
                    "video_url": (record["data"].get("video_information") or {}).get("video_url"),
                    "existing_fields": existing,
                    "requested_fields": missing,
                    "article": evidence,
                },
                ensure_ascii=False,
            )
            requests.append((evidence, job, context))
    return requests


def merge_passage_results(extra, requests, results):
    """Merge passage answers in source order; only passages that add fields are stored."""
    report = {
        "status": "ok",
        "accepted_fields": _retained_fields(extra),
        "fields_added": 0,
        "errors": [],
        "passages": len(requests),
        "model": MODELS["text"],
    }
    for (evidence, _, _), result in zip(requests, results):
        if result["status"] != "ok":
            report["errors"].append(
                {"source": evidence["source"], "error": result.get("error", "Extraction failed")}
            )
            continue
        accepted = fill_from_article(extra, result["analysis"], evidence)
        if accepted:
            store_evidence(extra, evidence)
            report["accepted_fields"].update(accepted)
            report["fields_added"] += len(accepted)
    if report["errors"]:
        report["status"] = "partial" if report["fields_added"] else "error"
    elif not report["passages"]:
        report["status"] = "skipped"
    extra.setdefault("stage_results", {})["factcheck"] = report
    return report


def generate_passages(model, prompts, batch_size):
    """Generate answers for (job, prompt) pairs, skipping prompts over the token budget."""
    outputs = [None] * len(prompts)
    runnable = []
    for index, (_, prompt) in enumerate(prompts):
        if model.count_tokens(prompt) > MAX_INPUT_TOKENS:
            outputs[index] = {
                "status": "error",
                "error": "Prompt exceeds the input token budget; no text was truncated",
            }
        else:
            runnable.append(index)
    for start in range(0, len(runnable), batch_size):
        group = runnable[start : start + batch_size]
        generated = model.generate_text([prompts[index][1] for index in group], MAX_NEW_TOKENS)
        for index, text in zip(group, generated):
            outputs[index] = parse_job_output(prompts[index][0], text)
    return outputs


def run(records, output, *, model=None, batch_size=4, resume=False):
    def process(items):
        from stages.qwen import shared_qwen

        qwen = model or shared_qwen(MODELS["text"])
        per_record, prompts = [], []
        for record, extra in items:
            prune_unlinked_evidence(extra, "article_passage")
            requests = passage_requests(record, extra)
            per_record.append(requests)
            prompts.extend(
                (job, qwen.text_prompt(COMMON_RULES, job["instructions"] + "\n\nEVIDENCE:\n" + context))
                for _, job, context in requests
            )
        outputs = generate_passages(qwen, prompts, batch_size)
        offset = 0
        for (_, extra), requests in zip(items, per_record):
            merge_passage_results(extra, requests, outputs[offset : offset + len(requests)])
            offset += len(requests)

    return run_records("factcheck", records, output, process, batch_size=batch_size, resume=resume)
