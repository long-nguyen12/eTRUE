
from copy import deepcopy


CLAIM_RATINGS = (
    "True",
    "Mostly True",
    "Mixture",
    "Mostly False",
    "False",
    "Miscaptioned",
    "Correct Attribution",
    "Fake",
)


VERIFICATION_DEFAULTS = {
    "provenance": {
        "provenance_status": None,
        "earliest_known_url": None,
        "earliest_known_date": None,
        "near_duplicate_matches": [],
        "previous_context_summary": None,
        "provenance_mismatch": None,
    },
    "source": {
        "uploader_name": None,
        "uploader_profile": None,
        "original_source_name": None,
        "source_type": None,
        "source_is_uploader": None,
        "source_mismatch": None,
    },
    "date": {
        "claimed_date": None,
        "video_upload_date": None,
        "earliest_online_date": None,
        "estimated_date": None,
        "capture_date_granularity": None,
        "date_mismatch_type": None,
    },
    "location": {
        "claimed_location": None,
        "candidate_locations": [],
        "visual_location_clues": [],
        "verified_location": None,
        "verified_coordinates": None,
        "location_mismatch_type": None,
    },
    "motivation": {
        "claimed_framing": None,
        "original_caption": None,
        "original_description": None,
        "original_context_category": None,
        "context_mismatch_type": None,
    },
}


def empty_verification():
    return deepcopy(VERIFICATION_DEFAULTS)


def project_verification(verification):
    verification = verification or {}
    projected = {}
    for pillar, defaults in VERIFICATION_DEFAULTS.items():
        values = verification.get(pillar) or {}
        projected[pillar] = {
            field: deepcopy(values.get(field) or [])
            if isinstance(default, list)
            else deepcopy(values.get(field))
            for field, default in defaults.items()
        }
    return projected


# Fields renamed since older sidecars, results and website payloads were written.
LEGACY_FIELD_NAMES = {"motivation": {"motivation_mismatch_type": "context_mismatch_type"}}


def rename_legacy_fields(verification):
    """Rename legacy fields in a {pillar: fields} mapping in place; return whether anything changed."""
    changed = False
    for pillar, renames in LEGACY_FIELD_NAMES.items():
        values = (verification or {}).get(pillar)
        if not isinstance(values, dict):
            continue
        for old, new in renames.items():
            if old in values:
                value = values.pop(old)
                if values.get(new) is None:
                    values[new] = value
                changed = True
    return changed


def record_pillars(record):
    """Return the five pillars of a sidecar or result in either layout.

    Current files keep pillars at the top level; older files and website
    payloads nest them under ``verification``.
    """
    record = record or {}
    nested = record.get("verification")
    source = nested if isinstance(nested, dict) else record
    pillars = {pillar: dict(source.get(pillar) or {}) for pillar in VERIFICATION_DEFAULTS}
    rename_legacy_fields(pillars)
    return project_verification(pillars)
