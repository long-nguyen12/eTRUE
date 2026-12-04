import os
import re
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

from pillars.provenance import _same_url, apply_search_provenance
from stages.runner import each_record, run_records
from stages.search_clients import MAX_QUERIES, google_image_matches, select_keyframes, text_search
from stages.web import wayback_earliest
from utils.evidence import add_evidence, remove_evidence_type
from utils.errors import optional_result
from utils.files import now, trim
from utils.http import thread_session
from utils.json_ld import fetch_page_metadata, public_http_url
from utils.records import frame_paths, normalize_date
from utils.social_url import normalize_social_url


def quoted_phrase(value):
    text = re.sub(r"\s+", " ", str(value or "")).strip().replace('"', "")
    words = text.split()
    return '"' + " ".join(words[:18]) + '"' if len(words) >= 4 else None


def build_query_specs(record, extra):
    data = record["data"]
    video = data.get("video_information") or {}
    values = [
        ("transcript", extra["normalized_video_information"].get("video_transcript")),
        ("caption", extra["motivation"].get("original_caption") or video.get("video_headline")),
        ("claim", data.get("claim")),
    ]

    source = extra.get("source") or {}
    accounts = [source.get("uploader_name"), source.get("original_source_name")]
    accounts += [
        handle
        for evidence in extra.get("evidence") or []
        # Dots only inside a handle: "@glass1776." at the end of a sentence is "@glass1776" (L7).
        for handle in re.findall(
            r"@[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*", str(evidence.get("observation") or "")
        )
    ]

    queries = [
        {"query": quoted_phrase(value), "query_type": query_type}
        for query_type, value in values
    ]
    queries += [
        {"query": '"' + str(account).strip().replace('"', "") + '"', "query_type": "account"}
        for account in accounts
        if account
    ]
    # Kept in priority order (transcript, caption, claim, then accounts) up to MAX_QUERIES.
    unique, seen = [], set()
    for item in queries:
        query = item["query"]
        if query and query.casefold() not in seen:
            seen.add(query.casefold())
            unique.append(item)
    return unique[:MAX_QUERIES]


def _same_page(left, right):
    # twitter.com/user/status/<id> redirects to x.com/<Handle>/status/<id>: the same post.
    return _same_url(left, right) or _same_url(
        normalize_social_url(left, resolve_redirects=False),
        normalize_social_url(right, resolve_redirects=False),
    )


def page_metadata(item, metadata):
    # What a fetched page adds to a search result (A1). A page that redirected elsewhere (a login
    # wall, a consent page, a home page) describes that page, so it adds nothing. The result keeps
    # its own title and snippet, and a canonical URL naming the home page is not taken.
    if not metadata or not _same_page(metadata.get("final_url") or item["url"], item["url"]):
        return {}
    if urlsplit(metadata.get("canonical_url") or "").path.strip("/") in {"", "undefined"}:
        metadata = {key: value for key, value in metadata.items() if key not in {"canonical_url", "webpage_url"}}
    return {key: value for key, value in metadata.items() if not item.get(key)}


def enrich_candidates(candidates, errors):
    def enrich_one(item):
        session = thread_session()
        metadata = optional_result(
            errors,
            item["url"] + " metadata",
            lambda: fetch_page_metadata(session, item["url"], include_article_text=True),
        )
        item.update(page_metadata(item, metadata))
        # Wayback allows ~20 calls/minute: a page that states its own publication date
        # needs no archive date (the candidate date is the earliest of the two).
        if normalize_date(item.get("published_at")):
            return
        archive_target = item.get("canonical_url") or item.get("final_url") or item["url"]
        if not public_http_url(archive_target):
            return
        archive = optional_result(
            errors, item["url"] + " Wayback", lambda: wayback_earliest(archive_target, session)
        )
        if archive:
            item["archive_first_seen"] = archive["date"]
            item["archive_url"] = archive["snapshot_url"]

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(enrich_one, candidates))


def search_record(record, extra, source, output, text_search_api, vision_key):
    provider, search = text_search_api
    result = {
        "status": "ok",
        "retrieved_at": now(),
        "results": [],
        "errors": [],
        "search_provider": provider,
    }

    def fetch_query(query_spec):
        query = query_spec["query"]
        errors = []
        items = optional_result(
            errors,
            provider + " " + query,
            lambda: search(thread_session(), query),
        )
        return query_spec, items, errors

    query_specs = build_query_specs(record, extra)
    with ThreadPoolExecutor(max_workers=len(query_specs) or 1) as executor:
        fetched = list(executor.map(fetch_query, query_specs))

    if fetched and all(items is None for _, items, _ in fetched):
        # Every query failed: an "ok" status would let --resume skip this record forever.
        result["status"] = "error"
        result["error"] = "All %d search queries failed" % len(fetched)

    seen = set()
    for query_spec, items, errors in fetched:
        result["errors"].extend(errors)
        for item in items or []:
            if item["url"] not in seen:
                seen.add(item["url"])
                result["results"].append({**item, "query_type": query_spec["query_type"]})
    enrich_candidates(result["results"][:5], result["errors"])

    # The post thumbnail is the image that platforms and search engines index, so it goes
    # first; keyframes fill the remaining places (three images per record in total).
    thumbnail = ((extra.get("stage_results") or {}).get("web") or {}).get("thumbnail")
    images = [output / thumbnail["path"]] if thumbnail and (output / thumbnail["path"]).is_file() else []
    images += select_keyframes(frame_paths(source, record), 3 - len(images))
    if vision_key and images:
        image_search = optional_result(
            result["errors"],
            "Google Vision",
            lambda: google_image_matches(thread_session(), vision_key, images, source=source),
        )
        if image_search is not None:
            enrich_candidates(image_search.get("pages") or [], image_search.setdefault("errors", []))
            result["image_search"] = image_search
        elif result["status"] == "ok":
            # Without reverse image search the record is incomplete: --resume runs it again (B2).
            result["status"] = "partial"
    elif not vision_key:
        result["image_search_status"] = "skipped: GOOGLE_CLOUD_VISION_API_KEY is not set"
    else:
        result["image_search_status"] = "skipped: no thumbnail or keyframes"
    return result


def add_search_evidence(extra, result):
    remove_evidence_type(extra, "provenance_search_candidate")
    remove_evidence_type(extra, "provenance_image_candidate")
    evidence_by_url = {}
    for item in result.get("results") or []:
        observation = ". ".join(
            value for value in (item.get("title"), item.get("description")) if value
        )
        evidence_id = add_evidence(
            extra,
            "provenance_search_candidate",
            item["url"],
            trim(observation, 700),
            provider=result.get("search_provider") or "Brave Search",
            query=item.get("query"),
            query_type=item.get("query_type"),
            rank=item.get("rank"),
            retrieved_at=result.get("retrieved_at"),
            canonical_url=item.get("canonical_url"),
            author=item.get("author"),
            site_name=item.get("site_name"),
            published_at=item.get("published_at"),
            archive_first_seen=item.get("archive_first_seen"),
            archive_url=item.get("archive_url"),
        )
        evidence_by_url[item["url"]] = evidence_id
        if item.get("canonical_url"):
            evidence_by_url[item["canonical_url"]] = evidence_id

    image_search = result.get("image_search") or {}
    for page in image_search.get("pages") or []:
        image_urls = page.get("image_urls") or (
            (page.get("full_images") or []) + (page.get("partial_images") or [])
        )
        observation = ". ".join(
            value
            for value in (
                page.get("title"),
                page.get("description"),
                page.get("context_excerpt"),
            )
            if value
        )
        evidence_id = add_evidence(
            extra,
            "provenance_image_candidate",
            page["url"],
            trim(observation, 1200)
            or "Page containing a matching keyframe image.",
            provider="Google Cloud Vision Web Detection",
            match_types=page.get("match_types"),
            matched_frames=page.get("matched_frames"),
            match_count=page.get("match_count"),
            image_urls=image_urls,
            canonical_url=page.get("canonical_url"),
            author=page.get("author"),
            site_name=page.get("site_name"),
            published_at=page.get("published_at"),
            archive_first_seen=page.get("archive_first_seen"),
            archive_url=page.get("archive_url"),
            retrieved_at=result.get("retrieved_at"),
        )
        evidence_by_url[page["url"]] = evidence_id
        if page.get("canonical_url"):
            evidence_by_url[page["canonical_url"]] = evidence_id
    return evidence_by_url


def search_one(record, extra, source, output, text_search_api, vision_key):
    result = search_record(record, extra, source, output, text_search_api, vision_key)
    # Nothing is applied from a partial result: provenance can replace original_caption, which
    # the caption query reads, and the rerun must start from the same record (B2).
    if result.get("status") == "ok":
        evidence_by_url = add_search_evidence(extra, result)
        apply_search_provenance(
            extra,
            result.get("image_search") or {},
            evidence_by_url,
            result.get("results") or [],
        )
    extra.setdefault("stage_results", {})["search"] = result


def run(records, source, output, *, workers=4, resume=False):
    from dotenv import load_dotenv

    load_dotenv()
    # Raises before any record is processed when no search API key is configured.
    text_search_api = text_search()
    vision_key = os.environ.get("GOOGLE_CLOUD_VISION_API_KEY")
    return run_records(
        "search",
        records,
        output,
        each_record(lambda record, extra: search_one(record, extra, source, output, text_search_api, vision_key)),
        workers=workers,
        resume=resume,
    )
