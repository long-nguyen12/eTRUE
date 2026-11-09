import hashlib
import json


def add_field_evidence(extra, field, evidence_ids):
    links = extra.setdefault("field_evidence", {}).setdefault(field, [])
    for evidence_id in evidence_ids:
        if evidence_id not in links:
            links.append(evidence_id)


def build_evidence(evidence_type, source, observation, **details):
    """Create an evidence item with a content-derived ID without storing it."""
    identity = json.dumps(
        [evidence_type, str(source), str(observation), details.get("model")],
        ensure_ascii=False,
        sort_keys=True,
    )
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:10]
    evidence = {
        "id": evidence_type.replace("_", "-") + "-" + digest,
        "type": evidence_type,
        "source": str(source),
        "observation": observation,
    }
    evidence.update({key: value for key, value in details.items() if value is not None})
    return evidence


def store_evidence(extra, evidence, fields=()):
    existing = {item["id"] for item in extra.setdefault("evidence", [])}
    if evidence["id"] not in existing:
        extra["evidence"].append(evidence)
    for field in fields:
        add_field_evidence(extra, field, [evidence["id"]])
    return evidence["id"]


def add_evidence(extra, evidence_type, source, observation, fields=(), **details):
    evidence = build_evidence(evidence_type, source, observation, **details)
    return store_evidence(extra, evidence, fields)


def _remove_evidence_ids(extra, removed):
    extra["evidence"] = [
        evidence for evidence in extra.get("evidence", []) if evidence.get("id") not in removed
    ]
    for field, evidence_ids in list(extra.get("field_evidence", {}).items()):
        remaining = [evidence_id for evidence_id in evidence_ids if evidence_id not in removed]
        if remaining:
            extra["field_evidence"][field] = remaining
        else:
            del extra["field_evidence"][field]


def remove_evidence_type(extra, evidence_type):
    _remove_evidence_ids(
        extra,
        {
            evidence["id"]
            for evidence in extra.get("evidence", [])
            if evidence.get("type") == evidence_type
        },
    )


def prune_unlinked_evidence(extra, evidence_type):
    """Drop evidence of one type that no field references."""
    linked = {
        evidence_id
        for evidence_ids in (extra.get("field_evidence") or {}).values()
        for evidence_id in evidence_ids
    }
    _remove_evidence_ids(
        extra,
        {
            evidence["id"]
            for evidence in extra.get("evidence", [])
            if evidence.get("type") == evidence_type and evidence["id"] not in linked
        },
    )
