import hashlib
import json
import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit



def canonical_source(source):
    source = str(source).strip()
    parsed = urlsplit(source)
    if parsed.scheme not in {"http", "https"}:
        return source
    query = [
        (k, v)
        for k, v in parse_qsl(parsed.query)
        if not k.lower().startswith("utm_") and k.lower() not in {"fbclid", "gclid"}
    ]
    return urlunsplit(
        (
            "https",
            parsed.netloc.lower(),
            parsed.path.rstrip("/"),
            urlencode(sorted(query)),
            "",
        )
    )


def normalized_text(value):
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


# Quote marks and invisible characters a model may rewrite or drop when it copies a passage.
LOOSE_CHARS = frozenset("'\"\u2018\u2019\u201c\u201d\u200b\u200c\u200d\ufeff")


def _loose_text(value):
    # normalized_text without LOOSE_CHARS, and the index in value of each character it keeps.
    chars, origins = [], []
    for index, char in enumerate(str(value or "")):
        if char in LOOSE_CHARS:
            continue
        if char.isspace():
            if chars and chars[-1] != " ":
                chars.append(" ")
                origins.append(index)
            continue
        for folded in char.casefold():
            chars.append(folded)
            origins.append(index)
    return "".join(chars), origins


def _source_passage(quote, observation):
    # The observation's own passage that quote copies with different quote marks, e.g. Qwen
    # writes a straight apostrophe for the page's curly one. None when quote is not in the
    # observation even then.
    observation = str(observation or "")
    needle = _loose_text(quote)[0].strip()
    text, origins = _loose_text(observation)
    found = text.find(needle) if needle else -1
    if found < 0:
        return None
    start, end = origins[found], origins[found + len(needle) - 1] + 1
    # Keep the quote marks that touch the passage, e.g. both ends of a quoted slogan.
    while start > 0 and observation[start - 1] in LOOSE_CHARS:
        start -= 1
    while end < len(observation) and observation[end] in LOOSE_CHARS:
        end += 1
    return " ".join(observation[start:end].split())


class EvidenceStore:
    def __init__(self):
        self._items = {}

    @property
    def items(self):
        return list(self._items.values())

    def restore(self, items):
        self._items = {item["id"]: dict(item) for item in items}

    def add(
        self,
        type,
        source,
        observation,
        *,
        method,
        published_at=None,
        verified=False,
        **details
    ):
        source = canonical_source(source)
        identity = json.dumps(
            [source, normalized_text(observation)], ensure_ascii=False
        )
        evidence_id = "ev-" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
        if evidence_id not in self._items:
            self._items[evidence_id] = {
                "id": evidence_id,
                "type": type,
                "source": source,
                "observation": str(observation),
                "method": method,
                "published_at": published_at,
                "verified": bool(verified),
                **details,
            }
        elif verified and not self._items[evidence_id]["verified"]:
            self._items[evidence_id].update(
                type=type,
                method=method,
                verified=True,
                published_at=published_at,
                **details
            )
        return evidence_id


def validate_citations(citations, evidence, *, decisive=False):
    by_id = {item["id"]: item for item in evidence}
    valid = []
    if not isinstance(citations, list):
        return valid
    for citation in citations:
        if not isinstance(citation, dict):
            continue
        if not isinstance(citation.get("evidence_id"), str):
            continue
        item = by_id.get(citation.get("evidence_id"))
        quote = citation.get("quote")
        if not item or not isinstance(quote, str) or len(quote.strip()) < 8:
            continue
        if decisive and (
            not item.get("verified")
            or item.get("type")
            not in {
                "retrieved_page",
                "platform_metadata",
                "archive_record",
                "geocoder_result",
            }
        ):
            continue
        if normalized_text(quote) in normalized_text(item.get("observation")):
            quote = quote.strip()
        else:
            # Keep the page's own text, so every kept quote is still an exact passage of it.
            quote = _source_passage(quote, item.get("observation"))
            if quote is None or len(quote) < 8:
                continue
        row = {"evidence_id": item["id"], "quote": quote}
        if row not in valid:
            valid.append(row)
    return valid
