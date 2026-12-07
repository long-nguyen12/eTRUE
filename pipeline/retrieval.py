import json
import math
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote, urljoin, urlsplit, urlunsplit

import requests
from bs4 import BeautifulSoup

from stages.search_clients import (
    SERPER_URL,
    SearchQuotaExceeded,
    api_keys,
    check_api_key,
    google_image_matches,
    key_ring,
    select_keyframes,
)
from stages.geocode import classify_location_mismatch, geocode
from stages.location import load_recognizer
from stages.location_extraction import extract_candidates
from stages.web import save_thumbnail, wayback_earliest
from utils.cache import cached
from utils.errors import StopRun
from utils.files import trim
from utils.http import request
from utils.json_ld import _date_value, json_ld_nodes, public_http_url
from utils.media_metadata import CORE_METADATA_FIELDS, extract_media
from utils.ytdlp import cookie_file_from_env

from .assessment import _video_context
from .output_schemas import _object

MAX_GEOCODED_PLACES = 6
MAX_LINKS = 10
MAX_QUESTIONS = 3
MAX_EVIDENCES = 3
RELEVANCE_WINDOW = 250
SENTENCE_END = re.compile(r"[.!?][\"')\]]*$")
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
    for secret in api_keys("SERPER_API_KEY"):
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


INITIAL_QUESTION_PROMPT = """Based on the provided Video_information and Claim, generate a series of professional, detailed
questions to comprehensively assess the authenticity of the video content and verify the accuracy of the Claim.

Requirements:
1. Primary_Question: generate 1 crucial question addressing the most significant or potentially dubious aspect of the
Claim. This question should target the core issue, most effectively validating the Claim and video content
authenticity.
2. Secondary_Questions: generate 2 to 4 secondary questions, each targeting a different potential point of contention
in the Claim.
- Each secondary question should focus on Claim content not addressed by the primary question.
- Ensure secondary questions cover all potentially problematic aspects of the Claim.
- Secondary questions should be distinct, each addressing a different point of contention.
- The number of secondary questions should flexibly range from 2 to 4, based on the Claim's complexity and number of
contentious points.
General rules:
- Each question should be a complete sentence, not exceeding 20 words.
- Questions should be clear, specific, and directly aimed at verifying authenticity.
- Questions should consider the relevant context provided in the Video_information.

Analysis steps:
1. Carefully analyze the Claim, identifying all potential points of contention.
2. Focus the primary question on the most critical or likely contentious point.
3. Allocate remaining contentious points to secondary questions, ensuring comprehensive coverage.
4. Determine the appropriate number of secondary questions (2-4) based on the quantity and significance of
contentious points.
5. Reference the Video_information to ensure questions are relevant to the video content.
6. Review and refine each question according to the general rules.
"""

QUERY_PROMPT = """In order to better answer the question in New_Question, determine what information is required and
design two new queries to search for this information on Google. These two queries should be specifically aimed at
retrieving relevant information from the web to better answer the question. The queries should focus on different
aspects and not be repetitive. The Claim and Video_information are just background information, and the
queries should focus on answering the new question. Ensure that the queries are in a format suitable for entering
into a Google search.

Step 1: generate the searching_goal to answer this question: a detailed and specific explanation that clearly
defines the objective the query aims to achieve.
Step 2: generate 1 professional search query for each goal: a concise search query (max 10 words) for one aspect,
suitable for Google Search.
"""


def _string(maximum):
    return {"type": "string", "minLength": 1, "maxLength": maximum}


QUESTIONS_SCHEMA = _object({
    "Primary_Question": _string(300),
    "Secondary_Questions": {"type": "array", "items": _string(300), "minItems": 2, "maxItems": 4},
})
QUERIES_SCHEMA = _object({
    "Queries": {
        "type": "array",
        "items": _object({"searching_goal": _string(400), "query": _string(150)}),
        "minItems": 2,
        "maxItems": 2,
    },
})


def _ask(runtime, trace, prompt, data, schema, max_new_tokens):
    trace["llm_calls"] += 1
    return runtime.generate(
        prompt, data, max_new_tokens=max_new_tokens, output_model=schema, external_knowledge=True
    )


def _serper(session, keys, query):
    return cached("serper10", query, lambda: _serper_top(session, keys, query))


def _serper_top(session, keys, query):
    while True:
        index, api_key = keys.current()
        response = request(
            session,
            "POST",
            SERPER_URL,
            provider="serper",
            headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
            json={"q": query, "num": MAX_LINKS},
            timeout=20,
        )
        try:
            check_api_key("Serper", "SERPER_API_KEY", response)
            break
        except SearchQuotaExceeded as error:
            keys.reject(index, error, response.status_code)
    response.raise_for_status()
    return [
        {
            "url": item["link"],
            "title": trim(item.get("title"), 300),
            "snippet": trim(item.get("snippet"), 500),
            "date": item.get("date"),
            "rank": item.get("position") or rank,
        }
        for rank, item in enumerate((response.json().get("organic") or [])[:MAX_LINKS], 1)
        if item.get("link")
    ]


def _fetch_pages(session, urls, fetched, errors):
    missing = {}
    for url in urls:
        key = _url_key(url)
        if key not in fetched:
            missing.setdefault(key, url)
    if not missing:
        return
    with ThreadPoolExecutor(max_workers=len(missing)) as pool:
        futures = {key: pool.submit(inspect_page, session, url) for key, url in missing.items()}
    for key, future in futures.items():
        fetched[key] = None
        try:
            fetched[key] = future.result()
        except ImportError:
            raise
        except Exception as error:
            _error(errors, "retrieval.page", error)


def _bag(text):
    return Counter(re.findall(r"\w\w+", text.casefold()))


def _similarity(left, right):
    norm = math.sqrt(sum(count * count for count in left.values()) * sum(count * count for count in right.values()))
    return sum(count * right[word] for word, count in left.items()) / norm if norm else 0.0


def _window(body, snippet):
    words = body.split()
    if len(words) < 50:
        return None
    if len(words) <= 2 * RELEVANCE_WINDOW:
        return " ".join(words)
    sentences, start = [], 0
    for end, word in enumerate(words, 1):
        if SENTENCE_END.search(word) or end == len(words):
            sentences.append((start, end))
            start = end
    target = _bag(snippet)
    first, last = max(sentences, key=lambda span: _similarity(target, _bag(" ".join(words[span[0]:span[1]]))))
    last = min(last, first + RELEVANCE_WINDOW)
    return " ".join(words[max(0, first - RELEVANCE_WINDOW):last + RELEVANCE_WINDOW])


def _search(session, keys, queries, fetched, errors):
    results = []
    for query in queries:
        try:
            found = _serper(session, keys, query)
        except (ImportError, StopRun):
            raise
        except Exception as error:
            _error(errors, "retrieval.search", error)
            continue
        results += [{**item, "query": query} for item in found if _allowed_url(item["url"])]
    _fetch_pages(session, [item["url"] for item in results], fetched, errors)
    ranked, seen = [], set()
    for item in sorted(results, key=lambda item: item["rank"]):
        key = _url_key(item["url"])
        if key in seen:
            continue
        seen.add(key)
        page = fetched.get(key)
        ranked.append({**item, "page": page, "content": _window(page["body"], item["snippet"]) if page else None})
    return ranked


def _add_page(store, page, text):
    observation = text
    for label, field in (
        ("Page author", "author"),
        ("Site name", "site_name"),
        ("Publication date (not capture date)", "published_at"),
    ):
        if page.get(field):
            observation += "\n" + label + ": " + str(page[field])
    return store.add(
        "retrieved_page",
        page["source"],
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


def _add_result(store, item, source, archive_urls):
    page = item["page"]
    if item["content"]:
        _add_page(store, page, item["content"])
        if source not in archive_urls and not page.get("published_at"):
            archive_urls.append(source)
    observation = _clean(item["title"] + " " + item["snippet"], 1000)
    if observation:
        store.add(
            "search_candidate",
            source,
            observation,
            method="serper",
            verified=False,
            query=item["query"],
            rank=item["rank"],
            canonical_url=page["canonical_url"] if page else item["url"],
        )


def _investigate(runtime, payload, media, store, errors, session, keys, archive_urls):
    data = {"Claim": payload["claim"], "Video_information": _video_context(store, payload, media.get("analysis"))}
    trace = {"llm_calls": 0, "questions": []}
    try:
        generated = _ask(runtime, trace, INITIAL_QUESTION_PROMPT, data, QUESTIONS_SCHEMA, 1024)
    except (ImportError, StopRun):
        raise
    except Exception as error:
        _error(errors, "retrieval.question", error)
        return trace
    fetched, kept = {}, set()
    for question in [generated["Primary_Question"], *generated["Secondary_Questions"]][:MAX_QUESTIONS]:
        step = {"question": question}
        trace["questions"].append(step)
        try:
            step["queries"] = _ask(
                runtime, trace, QUERY_PROMPT, {**data, "New_Question": {"Question": question}}, QUERIES_SCHEMA, 768
            )["Queries"]
        except (ImportError, StopRun):
            raise
        except Exception as error:
            _error(errors, "retrieval.query", error)
            continue
        ranked = _search(session, keys, [item["query"] for item in step["queries"]], fetched, errors)
        step["results"] = [
            {"url": item["url"], "query": item["query"], "rank": item["rank"], "usable": bool(item["content"])}
            for item in ranked
        ]
        pages, snippets = [], []
        for item in ranked:
            if len(pages) == MAX_EVIDENCES:
                break
            source = item["page"]["source"] if item["page"] else _url_key(item["url"])
            group = pages if item["content"] else snippets
            if source in kept or len(group) == MAX_EVIDENCES:
                continue
            kept.add(source)
            group.append(source)
            _add_result(store, item, source, archive_urls)
        step.update(pages=pages, snippets=snippets)
    return trace


def collect_evidence(payload, components, media, store, errors, work_dir, runtime):
    from dotenv import load_dotenv

    load_dotenv()
    serper_keys = api_keys("SERPER_API_KEY")
    if not serper_keys:
        raise RuntimeError("No text-search API key: set SERPER_API_KEY")
    serper = key_ring("Serper", "SERPER_API_KEY", serper_keys)
    vision_key = os.environ.get("GOOGLE_CLOUD_VISION_API_KEY")
    session = requests.Session()
    session.headers["User-Agent"] = "eTRUE-verification/1.0"
    pages = {}
    inspected = set()
    attempts = {"metadata": 0, "image": 0}
    limits = {"metadata": 4, "image": 4}
    archive_urls = []
    thumbnail = None
    trace = None

    def page_for(url, *, purpose):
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
            _add_page(store, page, page["body"])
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

        trace = _investigate(runtime, payload, media, store, errors, session, serper, archive_urls)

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
    return trace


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
