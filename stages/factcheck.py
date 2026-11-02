"""Fill missing annotations from quoted passages in fact-check/source articles."""

import json
import re
from copy import deepcopy

from pillars.date import _parse_date_value, apply_date_rules, date_is_grounded
from pillars.location import apply_location_rules, location_candidate_is_plausible
from pillars.motivation import apply_motivation_rules
from pillars.provenance import apply_provenance_rules, previous_context_is_useful
from pillars.source import apply_source_rules, source_name_is_grounded
from stages import MODELS
from stages.text import generate_prompt_result
from stages.text_validation import TEXT_BOOLEAN_FIELDS, TEXT_ENUM_FIELDS
from utils.evidence import add_evidence, add_field_evidence
from utils.files import read_json, write_json
from utils.json_ld import public_http_url
from utils.model_output import release_models
from utils.records import sidecar_path
from utils.schema import VERIFICATION_DEFAULTS
from utils.text import text_value_is_grounded
from stages.text_prompts import ARTICLE_PROMPT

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


def is_missing(value):
    return (
        value is None
        or value == []
        or (isinstance(value, str) and value.strip().casefold() in {"", "unknown"})
    )


def article_documents(record, extra):
    data = record["data"]
    documents = [
        {
            "source": data.get("url") or str(record.get("path", "dataset")),
            "text": data.get("content"),
        }
    ]
    search = (extra.get("automation") or {}).get("search") or {}
    pages = list(search.get("results") or [])
    pages += (search.get("image_search") or {}).get("pages") or []
    documents.extend(
        {
            "source": page.get("canonical_url") or page.get("url"),
            "text": page.get("article_text"),
        }
        for page in pages
    )
    by_source = {}
    for document in documents:
        text = document["text"]
        if not document["source"] or not isinstance(text, str) or not text.strip():
            continue
        key = document["source"].rstrip("/")
        if key not in by_source or len(text) > len(by_source[key]["text"]):
            by_source[key] = {"source": document["source"], "text": text.strip()}
    return list(by_source.values())


def article_chunks(text):
    for start in range(0, len(text), 5700):
        yield text[start : start + 6000]
        if start + 6000 >= len(text):
            break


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
    candidate = {"verification": verification, "field_evidence": {}}
    apply_source_rules(candidate, quotes, None, [])
    apply_provenance_rules(verification)
    apply_date_rules(verification)
    apply_location_rules(candidate, "", [])
    apply_motivation_rules(verification, None)
    if is_missing(context):
        verification["motivation"]["motivation_mismatch_type"] = None


def fill_from_article(extra, analysis, evidence):
    """Validate quotes and rules on a copy; commit only missing, cited fields."""
    if not isinstance(analysis, dict):
        return {}
    original = extra["verification"]
    proposed = {}
    observation = " ".join(evidence["observation"].split())
    for path, (pillar, field) in ARTICLE_FIELDS.items():
        if not is_missing(extra["verification"][pillar][field]):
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
    # Recheck after rejecting a proposal so another field cannot depend on it.
    while proposed:
        verification = deepcopy(original)
        for path, item in proposed.items():
            pillar, field = ARTICLE_FIELDS[path]
            verification[pillar][field] = item["value"]
        quotes = "\n".join(item["quote"] for item in proposed.values())
        _apply_rules(verification, quotes)

        # Existing inconsistencies must not prevent unrelated additions.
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
        extra["verification"][pillar][field] = item["value"]
        add_field_evidence(extra, "verification." + path, [evidence["id"]])
        accepted[path] = item
    return accepted


def supplement_record(record, extra, extract):
    previous = (extra.get("automation") or {}).get("factcheck") or {}
    retained = {
        path: item
        for path, item in (previous.get("accepted_fields") or {}).items()
        if path in ARTICLE_FIELDS
        and extra["verification"][ARTICLE_FIELDS[path][0]][ARTICLE_FIELDS[path][1]]
        == item["value"]
        and item["evidence_id"]
        in (extra.get("field_evidence") or {}).get("verification." + path, [])
    }
    report = {
        "status": "ok",
        "accepted_fields": retained,
        "fields_added": 0,
        "errors": [],
        "passages": 0,
        "model": MODELS["text"],
    }
    for document in article_documents(record, extra):
        for chunk in article_chunks(document["text"]):
            missing = [
                path
                for path, (pillar, field) in ARTICLE_FIELDS.items()
                if is_missing(extra["verification"][pillar][field])
            ]
            if not missing:
                break
            evidence_id = add_evidence(
                extra,
                "article_passage",
                document["source"],
                chunk,
            )
            evidence = next(
                item for item in extra["evidence"] if item["id"] == evidence_id
            )
            allowed = {
                path: sorted(TEXT_ENUM_FIELDS[field])
                for path in missing
                for _, field in [ARTICLE_FIELDS[path]]
                if field in TEXT_ENUM_FIELDS
            }
            job = {
                "name": "factcheck",
                "fields": tuple(missing),
                "max_new_tokens": 2048,
                "max_input_tokens": 6144,
                "instructions": ARTICLE_PROMPT
                + "\nAllowed categories:\n"
                + json.dumps(allowed, ensure_ascii=False),
            }
            context = json.dumps(
                {
                    "claim": record["data"].get("claim"),
                    "video_url": (record["data"].get("video_information") or {}).get(
                        "video_url"
                    ),
                    "existing_fields": {
                        path: extra["verification"][pillar][field]
                        for path, (pillar, field) in ARTICLE_FIELDS.items()
                        if not is_missing(extra["verification"][pillar][field])
                    },
                    "requested_fields": missing,
                    "article": evidence,
                },
                ensure_ascii=False,
            )
            report["passages"] += 1
            result = extract(job, context)
            if result["status"] != "ok":
                report["errors"].append(
                    {
                        "source": document["source"],
                        "error": result.get("error", "Extraction failed"),
                    }
                )
                continue
            accepted = fill_from_article(extra, result["analysis"], evidence)
            report["accepted_fields"].update(accepted)
            report["fields_added"] += len(accepted)
    if report["errors"]:
        report["status"] = "partial" if report["fields_added"] else "error"
    elif not report["passages"]:
        report["status"] = "skipped"
    extra.setdefault("automation", {})["factcheck"] = report
    return report


def run(records, output, model_cache, offline=False):
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(
        MODELS["text"],
        cache_dir=str(model_cache),
        local_files_only=offline,
    )
    model = Qwen3_5ForCausalLM.from_pretrained(
        MODELS["text"],
        cache_dir=str(model_cache),
        local_files_only=offline,
        dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device)
    model.eval()
    try:
        for record in records:
            path = sidecar_path(output, record["claim_id"])
            extra = read_json(path)
            report = supplement_record(
                record,
                extra,
                lambda job, evidence: generate_prompt_result(
                    model, tokenizer, device, job, evidence
                ),
            )
            write_json(path, extra)
            print(
                "factcheck",
                record["claim_id"],
                report["fields_added"],
                "fields added",
                flush=True,
            )
    finally:
        release_models(model, tokenizer)
