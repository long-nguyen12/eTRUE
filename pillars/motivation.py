from pillars.date import compare_date_values
from utils.text import word_overlap


CONTEXT_CATEGORIES = {
    "news / factual",
    "campaign / activism",
    "entertainment / commercial",
    "satire",
    "unknown",
}

LEGACY_CONTEXT_CATEGORIES = {
    "news report": "news / factual",
    "eyewitness": "news / factual",
    "official record": "news / factual",
    "archive": "news / factual",
    "campaign": "campaign / activism",
    "activism": "campaign / activism",
    "entertainment": "entertainment / commercial",
    "advertisement": "entertainment / commercial",
    "fiction/ai-generated/advertisement": "entertainment / commercial",
    "entertainment/fiction/ai-generated/advertisement": "entertainment / commercial",
}

MOTIVATION_MISMATCHES = {
    "honest",
    "satire transformed as real",
    "entertainment transformed as news",
    "old news transformed as current",
    "political reframing",
    "unknown",
}

LEGACY_MOTIVATION_MISMATCHES = {
    "same": "honest",
    "satire as real": "satire transformed as real",
    "entertainment as news": "entertainment transformed as news",
    "old news as current": "old news transformed as current",
}


def normalize_context_category(value):
    if not isinstance(value, str):
        return value
    cleaned = value.strip()
    return LEGACY_CONTEXT_CATEGORIES.get(cleaned.lower(), cleaned)


def normalize_motivation_mismatch(value):
    if not isinstance(value, str):
        return value
    cleaned = value.strip()
    return LEGACY_MOTIVATION_MISMATCHES.get(cleaned.lower(), cleaned)


def apply_motivation_rules(verification, protected_source):
    motivation = verification["motivation"]
    source = verification["source"]

    context = normalize_context_category(motivation.get("original_context_category"))
    if context not in CONTEXT_CATEGORIES:
        context = None
    motivation["original_context_category"] = context

    if context is None and protected_source:
        motivation["original_context_category"] = "news / factual"
    elif context is None and source.get("source_type") == "satire source":
        motivation["original_context_category"] = "satire"

    context = motivation.get("original_context_category")
    mismatch = normalize_motivation_mismatch(motivation.get("context_mismatch_type"))
    motivation["context_mismatch_type"] = mismatch
    claimed_framing = str(motivation.get("claimed_framing") or "").strip()
    if not context or not claimed_framing:
        motivation["context_mismatch_type"] = None
        return
    if mismatch not in MOTIVATION_MISMATCHES:
        motivation["context_mismatch_type"] = None
        return
    if context == "unknown" and mismatch != "unknown":
        motivation["context_mismatch_type"] = None
        return
    if mismatch == "satire transformed as real" and context != "satire":
        motivation["context_mismatch_type"] = None
    if mismatch == "entertainment transformed as news" and context != "entertainment / commercial":
        motivation["context_mismatch_type"] = None
    if mismatch == "old news transformed as current":
        comparison = compare_date_values(
            verification["date"].get("estimated_date"),
            verification["date"].get("claimed_date"),
        )
        if comparison != -1:
            motivation["context_mismatch_type"] = None
    if mismatch == "honest":
        original_text = " ".join(
            str(motivation.get(field) or "")
            for field in ("original_caption", "original_description")
        )
        if word_overlap(motivation.get("claimed_framing"), original_text) < 0.25:
            motivation["context_mismatch_type"] = None
