import json
import os
import re
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote, urljoin, urlsplit, urlunsplit

import requests
from bs4 import BeautifulSoup

from stages.search_clients import (
    MAX_QUERIES,
    google_image_matches,
    select_keyframes,
    text_search,
)
from stages.geocode import classify_location_mismatch, geocode
from stages.location import load_recognizer
from stages.location_extraction import extract_candidates
from stages.web import save_thumbnail, wayback_earliest
from utils.errors import StopRun
from utils.json_ld import _date_value, json_ld_nodes, public_http_url
from utils.media_metadata import CORE_METADATA_FIELDS, extract_media
from utils.ytdlp import cookie_file_from_env

MAX_GEOCODED_PLACES = 6
FACTCHECK_URL = re.compile(r"fact[\W_]*check", re.I)
PAGE_SHELL = re.compile(
    r"\b(?:this\s+post\s+is\s+only\s+available\s+in\s+the\s+x\s+app|"
    r"scan\s+to\s+get\s+app|sensitive\s+content|log\s+in|sign\s+in|sign\s+up|"
    r"post|youtube|msn|tiktok(?:\s*[-\u2013\u2014]\s*make\s+your\s+day)?)\b",
    re.I,
)


def is_factcheck_url(url):
    return bool(FACTCHECK_URL.search(str(url or "")))


def _allowed_url(url):
    return public_http_url(url) and not is_factcheck_url(url)


def _page_content(soup, title, description):
    ignored = {
        "this", "that", "with", "from", "have", "will", "when", "what",
        "news", "video", "watch", "breaking", "latest", "live", "updates",
    }

    def words(value):
        return set(re.findall(r"[^\W\d_]{4,}", value.casefold())) - ignored

    targets = words(title) or words(description or "")
    candidates = soup.find_all(["article", "main"])
    candidates += soup.find_all(attrs={"itemprop": "articleBody"})
    if not candidates:
        candidates = [soup.body or soup]

    def score(node):
        text = node.get_text(" ", strip=True)
        headings = node.find_all(["h1", "h2"])
        heading_match = max(
            (len(targets & words(tag.get_text(" ", strip=True))) for tag in headings),
            default=0,
        )
        return heading_match, len(targets & words(text[:1500])), -len(text)

    context = max(candidates, key=score)
    body = context.get_text(" ", strip=True)
    if (
        targets and len(body) < 300 and context.find(["h1", "h2"])
        and not targets & words(body)
    ):
        return None
    return body


def _meaningful_body(body, title):
    if not body or _clean(body).casefold() == title.casefold():
        return False
    text = PAGE_SHELL.sub(" ", body)
    text = re.sub(
        r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|"
        r"Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\b",
        " ", text, flags=re.I,
    )
    return (
        len(set(re.findall(r"[^\W\d_]{2,}", text.casefold()))) >= 4
        or len(re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", text)) >= 12
    )


def _url_key(url):
    parsed = urlsplit(url)
    return urlunsplit(
        (
            parsed.scheme.lower(),
            parsed.netloc.lower(),
            parsed.path or "/",
            parsed.query,
            "",
        )
    )


def _clean(value, maximum=12000):
    return re.sub(r"\s+", " ", str(value or "")).strip()[:maximum]


def _error(errors, stage, error):
    message = _clean(error, 500)
    for name in (
        "SERPER_API_KEY",
        "GOOGLE_CLOUD_VISION_API_KEY",
        "YTDLP_COOKIE_FILE",
    ):
        secret = os.environ.get(name)
        if secret:
            message = message.replace(secret, "[redacted]")
    message = re.sub(
        r"([?&](?:key|api_key|token)=)[^&\s]+", r"\1[redacted]", message, flags=re.I
    )
    errors.append({"stage": stage, "message": message})


def _download_html(session, url):
    response = session.get(url, timeout=20, allow_redirects=True, stream=True)
    try:
        response.raise_for_status()
        final_url = getattr(response, "url", None) or url
        redirects = [getattr(item, "url", "") for item in getattr(response, "history", [])]
        if not all(_allowed_url(item) for item in redirects + [final_url]):
            return None
        content_type = (response.headers.get("Content-Type") or "").lower()
        if content_type and "html" not in content_type and "text/plain" not in content_type:
            return None
        content = bytearray()
        for chunk in response.iter_content(chunk_size=65536):
            content.extend(chunk)
            if len(content) >= 5000000:
                return None
        html = bytes(content).decode(getattr(response, "encoding", None) or "utf-8", errors="replace")
    finally:
        response.close()
    return html, final_url


def _json_ld(soup):
    nodes = []
    for script in soup.find_all("script", attrs={"type": re.compile(r"ld\+json", re.I)}):
        try:
            structured = json.loads(script.string or script.get_text())
        except (TypeError, ValueError):
            continue
        for node in json_ld_nodes(structured):
            nodes.append(node)
    return nodes


def inspect_page(session, url, *, require_body=True):
    if not _allowed_url(url):
        return None
    downloaded = _download_html(session, url)
    if downloaded is None:
        return None
    html, final_url = downloaded
    soup = BeautifulSoup(html, "html.parser")
    canonical_tag = soup.find("link", rel=lambda value: value and "canonical" in value)
    canonical_url = (
        urljoin(final_url, canonical_tag.get("href")) if canonical_tag and canonical_tag.get("href") else final_url
    )
    og_url = soup.find("meta", attrs={"property": "og:url"})
    source_urls = [canonical_url] + ([urljoin(final_url, og_url["content"])] if og_url and og_url.get("content") else [])
    nodes = _json_ld(soup)
    if not all(_allowed_url(item) for item in source_urls):
        return None

    def meta(*names):
        for name in names:
            for attribute in ("property", "name", "itemprop"):
                node = soup.find("meta", attrs={attribute: name})
                if node and node.get("content"):
                    return _clean(node["content"])
        return None

    title_node = soup.find("title")
    title = meta("og:title", "twitter:title") or _clean(title_node.get_text(" ", strip=True) if title_node else "", 1000)
    description = meta("og:description", "description", "twitter:description")
    site_name = meta("og:site_name")
    author = meta("author", "article:author")
    published_at = _date_value(meta("article:published_time", "datePublished", "uploadDate", "date", "pubdate"))
    for node in nodes:
        published_at = published_at or _date_value(node.get("datePublished") or node.get("uploadDate"))
        node_author = node.get("author")
        if not author and isinstance(node_author, str):
            author = _clean(node_author)
        elif not author and isinstance(node_author, dict):
            author = _clean(node_author.get("name")) or None
    access_challenge = re.search(
        r"access denied|captcha|just a moment|attention required|sign in to continue", title, re.I
    )
    if access_challenge and require_body:
        return None
    for tag in soup.find_all(["script", "style", "noscript", "nav", "footer", "header", "form"]):
        tag.decompose()
    body_text = _page_content(soup, title, description)
    body = _clean(body_text) if not access_challenge and _meaningful_body(body_text, title) else ""
    if require_body and not body:
        return None
    return {
        "source": _url_key(canonical_url),
        "original_url": url,
        "final_url": final_url,
        "canonical_url": canonical_url,
        "title": title,
        "description": description,
        "body": body,
        "published_at": published_at,
        "author": author,
        "site_name": site_name,
    }


def _platform_metadata(post_url, session, errors):
    try:
        extraction = extract_media(post_url, session, cookie_file=cookie_file_from_env())
    except ImportError:
        raise
    except Exception as error:
        _error(errors, "retrieval.metadata", error)
        return None
    for error in extraction.get("errors") or []:
        _error(errors, "retrieval.metadata", error.get("message", "Metadata retrieval failed"))
    sources = extraction.get("field_sources") or {}
    raw = extraction.get("metadata") or {}
    metadata = {
        field: raw[field] for field in CORE_METADATA_FIELDS
        if raw.get(field) and sources.get(field) != "url_pattern"
    }
    if (
        not metadata
        or not all(_allowed_url(raw[field]) for field in ("canonical_url", "webpage_url") if raw.get(field))
        or is_factcheck_url(metadata.get("uploader_profile"))
    ):
        return None
    return metadata, {field: sources[field] for field in metadata if field in sources}, raw.get("thumbnail_url")


def build_queries(payload, components, media):
    values = [
        item.get("text")
        or " ".join(str(item.get(field) or "") for field in ("subject", "action")).strip()
        for item in components[:2]
    ]
    if not any(values):
        values = [payload["claim"]]
    values += [(payload.get("metadata") or {}).get("title"), payload.get("transcript")]
    analysis = media.get("analysis") or {}
    values += [analysis.get("ocr_text"), analysis.get("scene_summary")]
    queries = []
    for value in values:
        if isinstance(value, (dict, list)):
            if not value:
                continue
            value = json.dumps(value, ensure_ascii=False)
        text = " ".join(_clean(value).replace('"', "").split()[:30])
        if text and text.casefold() not in {query.casefold() for query in queries}:
            queries.append(text)
        if len(queries) == MAX_QUERIES - 1:
            break
    basis = queries[0] if queries else _clean(payload["claim"], 300)
    return queries + [
        basis + " (site:youtube.com OR site:x.com OR site:facebook.com OR site:tiktok.com)",
    ]


def collect_evidence(payload, components, media, store, errors, work_dir):
    from dotenv import load_dotenv

    load_dotenv()
    provider, search = text_search()
    vision_key = os.environ.get("GOOGLE_CLOUD_VISION_API_KEY")
    session = requests.Session()
    session.headers["User-Agent"] = "eTRUE-verification/1.0"
    pages = {}
    inspected = set()
    attempts = {"metadata": 0, "web": 0, "social": 0, "image": 0}
    limits = {"metadata": 4, "web": 3, "social": 4, "image": 4}
    archive_urls = []
    thumbnail = None

    def page_for(url, *, purpose="web"):
        if not _allowed_url(url):
            return None
        key = _url_key(url)
        if key in inspected:
            return pages.get(key)
        if attempts[purpose] >= limits[purpose]:
            return None
        inspected.add(key)
        attempts[purpose] += 1
        try:
            page = inspect_page(session, url, require_body=False)
        except ImportError:
            raise
        except Exception as error:
            _error(errors, "retrieval.page", error)
            return None
        if not page:
            return None
        pages[key] = page
        source = page["source"]
        if page["body"]:
            if source not in archive_urls and not page.get("published_at"):
                archive_urls.append(source)
            observation = page["body"]
            for label, field in (
                ("Page author", "author"),
                ("Site name", "site_name"),
                ("Publication date (not capture date)", "published_at"),
            ):
                if page.get(field):
                    observation += "\n" + label + ": " + str(page[field])
            store.add(
                "retrieved_page",
                source,
                observation,
                method="http",
                published_at=page["published_at"],
                verified=True,
                title=page["title"],
                final_url=page["final_url"],
                canonical_url=page["canonical_url"],
                author=page.get("author"),
                site_name=page.get("site_name"),
            )
        return page

    try:
        post_url = payload.get("post_url")
        if post_url and _allowed_url(post_url):
            archive_urls.insert(0, post_url)
            page_for(post_url, purpose="metadata")
            found = _platform_metadata(post_url, session, errors)
            if found:
                metadata, field_sources, thumbnail_url = found
                if thumbnail_url and _allowed_url(thumbnail_url):
                    try:
                        thumbnail = save_thumbnail(thumbnail_url, session, Path(work_dir))
                    except ImportError:
                        raise
                    except Exception as error:
                        _error(errors, "retrieval.thumbnail", error)
                store.add(
                    "platform_metadata",
                    post_url,
                    json.dumps(metadata, ensure_ascii=False),
                    method="platform_metadata",
                    verified=True,
                    metadata=metadata,
                    field_sources=field_sources,
                    requested_url=post_url,
                )

        for query in build_queries(payload, components, media):
            attempts["web"] = 0
            try:
                results = search(session, query)
            except (ImportError, StopRun):
                raise
            except Exception as error:
                _error(errors, "retrieval.search", error)
                continue
            for item in results or []:
                observation = _clean(
                    " ".join(
                        str(item.get(field) or "") for field in ("title", "description")
                    ),
                    1000,
                )
                page = page_for(
                    item.get("url"), purpose="social" if "site:" in query else "web"
                )
                if page and observation:
                    store.add(
                        "search_candidate",
                        page["source"],
                        observation,
                        method=provider.split()[0].lower(),
                        verified=False,
                        query=query,
                        rank=item.get("rank"),
                        canonical_url=page["canonical_url"],
                    )

        images = [thumbnail] if thumbnail else []
        images += select_keyframes([Path(frame) for frame in media.get("frames") or []], 3 - len(images))
        if vision_key and images:
            try:
                image_search = google_image_matches(session, vision_key, images)
                for message in image_search.get("errors") or []:
                    _error(errors, "retrieval.image", message)
                for item in image_search.get("pages") or []:
                    page = page_for(item.get("url"), purpose="image")
                    if page:
                        store.add(
                            "image_candidate",
                            page["source"],
                            _clean(item.get("title"), 1000)
                            or "Page containing an image similar to a supplied keyframe.",
                            method="google_vision",
                            verified=False,
                            matched_frames=item.get("matched_frames") or [],
                            match_types=item.get("match_types") or [],
                            match_count=item.get("match_count"),
                            image_urls=[
                                url
                                for url in item.get("image_urls") or []
                                if _allowed_url(url)
                            ],
                        )
            except ImportError:
                raise
            except Exception as error:
                _error(errors, "retrieval.image", error)
        elif not vision_key:
            _error(
                errors,
                "retrieval.image",
                "GOOGLE_CLOUD_VISION_API_KEY is not set; reverse image retrieval skipped",
            )

        for url in archive_urls[:5]:
            try:
                archive = wayback_earliest(url, session)
                if archive and _allowed_url(archive.get("url")):
                    store.add(
                        "archive_record",
                        archive["snapshot_url"],
                        "Earliest successful Wayback snapshot of "
                        + archive["url"]
                        + " was recorded on "
                        + archive["date"]
                        + "; this is an online availability date, not a capture date.",
                        method="wayback",
                        verified=True,
                        archive=archive,
                        requested_url=url,
                    )
            except ImportError:
                raise
            except Exception as error:
                _error(errors, "retrieval.archive", error)

        try:
            _geocode_places(components, media, store, errors, session)
        except ImportError:
            raise
        except Exception as error:
            _error(errors, "retrieval.geocode", error)
    finally:
        session.close()


@lru_cache(maxsize=1)
def _place_recognizer():
    return load_recognizer()


def _geocode_places(components, media, store, errors, session):
    analysis = media.get("analysis") or {}
    vision_places = [*(analysis.get("candidate_locations") or []), *(analysis.get("landmarks") or [])]
    sources = [
        {"category": "claim", "text": c.get("location") or c["text"], "source": c["id"],
         "known": (), "support_group": "claim"}
        for c in components
    ] + [
        {"category": "vision", "text": "\n".join(str(line) for line in analysis.get("ocr_text") or []),
         "source": "keyframe_analysis", "known": [str(place) for place in vision_places], "support_group": "vision"},
    ] + [
        {"category": "retrieved_page", "text": e["observation"], "source": e["id"],
         "known": (), "support_group": e["id"]}
        for e in store.items if e["type"] == "retrieved_page"
    ]
    candidates = extract_candidates(sources, _place_recognizer())
    claimed = [c for c in candidates if "claim" in c["sources"]]
    if not claimed:
        return
    selected = (claimed + [c for c in candidates if "claim" not in c["sources"]])[:MAX_GEOCODED_PLACES]
    claimed_names = [c["name"] for c in claimed]
    rows = {}
    for candidate in selected:
        result = geocode(candidate["name"], session, context=claimed_names)
        if result.get("error"):
            _error(errors, "retrieval.geocode", result["error"])
        rows[candidate["name"]] = result.get("result")
    for candidate in selected:
        row = rows[candidate["name"]]
        if not row:
            continue
        address = row.get("address") or {}
        observation = {
            "place": candidate["name"],
            "named_in": candidate["sources"],
            "named_as_event_place_in": candidate["event_sources"],
            "geocoded_as": row.get("display_name"),
            "place_type": row.get("addresstype") or row.get("type"),
            **{key: address[key] for key in ("city", "county", "state", "country", "country_code") if address.get(key)},
            "latitude": row.get("lat"),
            "longitude": row.get("lon"),
        }
        if "claim" not in candidate["sources"]:
            observation["relation_to_claimed_place"] = {
                name: {"unknown": "no mismatch found"}.get(relation, relation)
                for name in claimed_names
                if rows.get(name)
                and (relation := classify_location_mismatch(name, candidate["name"], rows[name], row))
            }
        store.add(
            "geocoder_result",
            "https://nominatim.openstreetmap.org/search?q=" + quote(candidate["name"]),
            json.dumps(observation, ensure_ascii=False),
            method="nominatim",
            verified=True,
            query=candidate["name"],
        )
