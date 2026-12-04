import re
from urllib.parse import urlsplit

from utils.evidence import add_field_evidence
from utils.records import canonical_video_key, normalize_date
from utils.text import containment_overlap


PROVENANCE_STATUSES = {
    "original",
    "earlier version found",
    "repost",
    "edited excerpt",
    "compilation",
    "screen recording",
    "unknown",
}


def previous_context_is_useful(value, claimed_framing, grounding_text):
    summary = re.sub(r"\s+", " ", str(value or "").strip())
    lowered = summary.lower()
    boilerplate = (
        "previous context summary",
        "not provided",
        "not relevant",
        "does not match",
        "provided information",
    )
    if len(summary) < 25 or any(phrase in lowered for phrase in boilerplate):
        return False
    if containment_overlap(summary, claimed_framing) >= 0.65:
        return False

    context_cue = re.search(
        r"\b(actually|originally|previously|filmed|recorded|depicts|footage|newsreel|archive)\b",
        lowered,
    )
    summary_words = set(re.findall(r"[a-z0-9]+", lowered))
    evidence_words = set(re.findall(r"[a-z0-9]+", str(grounding_text or "").lower()))
    return bool(summary_words) and (
        bool(context_cue)
        or len(summary_words & evidence_words) / len(summary_words) >= 0.45
    )


def apply_provenance_rules(verification):
    provenance = verification["provenance"]
    previous_context = provenance.get("previous_context_summary")
    claimed_framing = verification["motivation"].get("claimed_framing")

    if not previous_context or previous_context == claimed_framing:
        provenance["previous_context_summary"] = None
        provenance["provenance_mismatch"] = None

    if provenance.get("provenance_status") not in PROVENANCE_STATUSES:
        provenance["provenance_status"] = "unknown"

    # The text stage can take "earlier version found" from the fact-check article although the
    # record holds no earlier copy (L9). The label then needs its previous context, and the
    # earliest copy is unknown rather than the video itself.
    video_url = (verification.get("normalized_video_information") or {}).get("video_url")
    if (
        provenance["provenance_status"] == "earlier version found"
        and _same_url(provenance.get("earliest_known_url"), video_url)
    ):
        if provenance["previous_context_summary"]:
            provenance["earliest_known_url"] = provenance["earliest_known_date"] = None
            for field in ("provenance.earliest_known_url", "provenance.earliest_known_date"):
                (verification.get("field_evidence") or {}).pop(field, None)
        else:
            provenance["provenance_status"] = "unknown"


def _candidate_date(value):
    dates = [
        normalize_date(value.get(key))
        for key in ("published_at", "archive_first_seen", "date")
    ]
    dates = [date for date in dates if date]
    return min(dates) if dates else None


def _candidate_url(value):
    return value.get("canonical_url") or value.get("final_url") or value.get("url")


def _url_key(value):
    if not value:
        return None
    key = canonical_video_key(value, "")
    return str(value).rstrip("/").casefold() if key == "claim:" else key


def _same_url(left, right):
    return bool(left and right and _url_key(left) == _url_key(right))


def _cannot_be_copy(url):
    # A home page is dated by its first archive capture and a Wikipedia article by its creation,
    # not by when the video appeared on it (C3).
    parts = urlsplit(str(url))
    host = (parts.hostname or "").removeprefix("www.")
    return not parts.path.strip("/") or host == "wikipedia.org" or host.endswith(".wikipedia.org")


def _exact_search_phrase_is_present(item):
    if item.get("query_type") not in {"transcript", "caption"}:
        return False
    phrase = " ".join(str(item.get("query") or "").strip('"').casefold().split())
    haystack = " ".join(
        str(item.get(key) or "")
        for key in ("title", "description", "context_excerpt")
    )
    haystack = " ".join(haystack.casefold().split())
    return bool(phrase and phrase in haystack)


GENERATED_MATCH_SOURCES = {"reverse_image", "transcript_search", "caption_search"}


def _build_image_matches(pages):
    matches = []
    matched_pages = []
    for page in pages:
        url = _candidate_url(page)
        if not url or _cannot_be_copy(url):
            continue
        match_types = list(page.get("match_types") or [])
        if not set(match_types) & {"full", "partial"}:
            continue
        match = {
            "url": url,
            "date": _candidate_date(page),
            "source": "reverse_image",
            "match_types": match_types,
            "matched_frames": list(page.get("matched_frames") or []),
            "match_count": page.get("match_count")
            or len(page.get("matched_frames") or []),
        }
        matches.append({key: value for key, value in match.items() if value is not None})
        matched_pages.append(page)

    return matches, matched_pages


def _build_text_matches(text_results):
    matches = []
    matched_pages = []
    for item in text_results or []:
        if not _exact_search_phrase_is_present(item):
            continue
        url = _candidate_url(item)
        if not url or _cannot_be_copy(url):
            continue
        query_type = item["query_type"]
        match = {
            "url": url,
            "date": _candidate_date(item),
            "source": query_type + "_search",
            "match_types": ["exact " + query_type + " phrase"],
            "query": item.get("query"),
        }
        matches.append({key: value for key, value in match.items() if value is not None})
        matched_pages.append(item)

    return matches, matched_pages


def _merge_matches(matches):
    merged = {}
    for match in matches:
        key = _url_key(match.get("url")) or match.get("claim_id")
        if key not in merged or (
            match.get("source") not in GENERATED_MATCH_SOURCES
            and merged[key].get("source") in GENERATED_MATCH_SOURCES
        ):
            merged[key] = match
    matches = list(merged.values())
    matches.sort(key=lambda item: (item.get("date") is None, item.get("date") or "", item.get("url") or ""))
    return matches


def _collect_search_matches(extra, pages, text_results, evidence_by_url):
    provenance = extra["provenance"]
    matches = [
        match
        for match in provenance.get("near_duplicate_matches") or []
        if match.get("source") not in GENERATED_MATCH_SOURCES
    ]
    image_matches, image_pages = _build_image_matches(pages)
    text_matches, text_pages = _build_text_matches(text_results)
    matches = _merge_matches(matches + image_matches + text_matches)
    page_by_url = {}
    match_evidence = []
    for page in image_pages + text_pages:
        url = _candidate_url(page)
        page_by_url[url] = page
        evidence_id = evidence_by_url.get(page.get("url")) or evidence_by_url.get(url)
        if evidence_id:
            match_evidence.append(evidence_id)
    provenance["near_duplicate_matches"] = matches
    if match_evidence:
        add_field_evidence(
            extra, "provenance.near_duplicate_matches", match_evidence
        )
    return matches, page_by_url


def _select_earliest(matches, current):
    dated = [current] if current["date"] else []
    dated.extend({**match, "priority": 1} for match in matches if match.get("date"))
    return min(
        dated,
        key=lambda item: (
            item["date"], item.get("priority", 1), item.get("url") or ""
        ),
        default=None,
    )


def _apply_earliest_dates(extra, earliest, matches, current_url, existing_url):
    provenance = extra["provenance"]
    provenance["earliest_known_url"] = earliest.get("url")
    provenance["earliest_known_date"] = earliest["date"]
    if earliest.get("priority") == 0 or _same_url(earliest.get("url"), current_url):
        # The video's own upload date is not an earliest online date: without an archive
        # record or an earlier copy, earliest_online_date stays null.
        return
    online_dates = [earliest["date"]]
    if _same_url(existing_url, current_url) or any(
        _same_url(match.get("url"), existing_url)
        and match.get("source") not in GENERATED_MATCH_SOURCES
        for match in matches
    ):
        online_dates.append(
            normalize_date(extra["date"].get("earliest_online_date"))
        )
    extra["date"]["earliest_online_date"] = min(
        date for date in online_dates if date
    )


def _apply_earliest_context(extra, earliest, current, matches, page_by_url, evidence_by_url):
    provenance = extra["provenance"]
    current_url = current["url"]
    earliest_url = earliest.get("url")
    page = page_by_url.get(earliest_url)
    if _same_url(earliest_url, current_url):
        # An archived copy of the video's own URL dates the video (earliest_online_date), but it
        # is not an earlier version of the video (L9).
        provenance["provenance_status"] = "unknown"
        provenance["previous_context_summary"] = None
        return
    if not earliest_url:
        return
    if not page:
        if any(
            _same_url(match.get("url"), earliest_url)
            and match.get("source") not in GENERATED_MATCH_SOURCES
            for match in matches
        ):
            provenance["provenance_status"] = (
                "earlier version found"
                if current["date"] and earliest["date"] < current["date"]
                else "unknown"
            )
        return

    provenance["provenance_status"] = (
        "earlier version found"
        if current["date"] and earliest["date"] < current["date"]
        else "unknown"
    )
    evidence_id = evidence_by_url.get(page.get("url")) or evidence_by_url.get(earliest_url)
    evidence_ids = [evidence_id] if evidence_id else []
    for field in (
        "provenance.provenance_status",
        "provenance.earliest_known_url",
        "provenance.earliest_known_date",
        "date.earliest_online_date",
    ):
        add_field_evidence(extra, field, evidence_ids)

    motivation = extra["motivation"]
    title = page.get("title")
    description = page.get("description") or page.get("context_excerpt")
    context = " — ".join(value for value in (title, description) if value)
    if context and previous_context_is_useful(
        context,
        motivation.get("claimed_framing"),
        context,
    ):
        provenance["previous_context_summary"] = context[:800]
        add_field_evidence(
            extra,
            "provenance.previous_context_summary",
            evidence_ids,
        )
    if title:
        motivation["original_caption"] = title
        add_field_evidence(extra, "motivation.original_caption", evidence_ids)
    if description:
        motivation["original_description"] = description
        add_field_evidence(extra, "motivation.original_description", evidence_ids)

    source_name = page.get("author") or page.get("site_name")
    if source_name:
        extra["source"]["original_source_name"] = source_name
        add_field_evidence(extra, "source.original_source_name", evidence_ids)


def apply_search_provenance(
    extra,
    image_search,
    evidence_by_url=None,
    text_results=(),
):
    evidence_by_url = evidence_by_url or {}
    provenance = extra["provenance"]
    matches, page_by_url = _collect_search_matches(
        extra, (image_search or {}).get("pages") or [], text_results, evidence_by_url
    )
    current = {
        "url": extra.get("normalized_video_information", {}).get("video_url"),
        "date": normalize_date(extra["date"].get("video_upload_date")),
        "priority": 0,
    }
    existing_url = provenance.get("earliest_known_url")
    existing_date = normalize_date(provenance.get("earliest_known_date"))
    if existing_date and _same_url(existing_url, current["url"]):
        current["date"] = min(date for date in (current["date"], existing_date) if date)
    earliest = _select_earliest(matches, current)
    if earliest is None:
        if not any(match.get("source") not in GENERATED_MATCH_SOURCES for match in matches):
            provenance["provenance_status"] = "unknown"
            provenance["previous_context_summary"] = None
        return
    _apply_earliest_dates(extra, earliest, matches, current["url"], existing_url)
    _apply_earliest_context(
        extra, earliest, current, matches, page_by_url, evidence_by_url
    )
