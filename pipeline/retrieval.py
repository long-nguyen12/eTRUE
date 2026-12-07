from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re
from urllib.parse import quote, urljoin, urlsplit, urlunsplit

from bs4 import BeautifulSoup
import requests

from stages.geocode import classify_location_mismatch, geocode
from stages.location import load_recognizer
from stages.location_extraction import extract_candidates
from stages.search_clients import (
    MAX_QUERIES,
    google_image_matches,
    select_keyframes,
    text_search,
)
from stages.web import save_thumbnail, wayback_earliest
from utils.errors import StopRun
from utils.files import trim
from utils.http import thread_session
from utils.json_ld import _date_value, _node_types, json_ld_nodes, public_http_url
from utils.media_metadata import CORE_METADATA_FIELDS, extract_media
from utils.social_url import BROWSER_USER_AGENT, normalize_social_url
from utils.ytdlp import cookie_file_from_env

from .evidence import canonical_source

MAX_GEOCODED_PLACES = 6
MAX_LINKS = 10
MAX_EVIDENCES_PER_QUERY = 3
MAX_SNIPPETS_PER_QUERY = 3
MAX_QUERY_WORDS = 12
RELEVANCE_WINDOW = 250
MIN_PASSAGE_WORDS = 35
MIN_PASSAGE_CJK = 80

FACTCHECK_DOMAINS = frozenset({
    "snopes.com",
    "politifact.com",
    "factcheck.org",
    "fullfact.org",
    "leadstories.com",
    "checkyourfact.com",
    "verifythis.com",
    "truthorfiction.com",
    "misbar.com",
    "logicallyfacts.com",
    "africacheck.org",
    "dubawa.org",
    "pesacheck.org",
    "mythdetector.com",
    "mythdetector.ge",
    "altnews.in",
    "boomlive.in",
    "factly.in",
    "vishvasnews.com",
    "newschecker.in",
    "factcrescendo.com",
    "factcheck.afp.com",
    "factuel.afp.com",
    "factual.afp.com",
    "checamos.afp.com",
    "hoax-slayer.net",
    "hoax-slayer.com",
    "hoaxorfact.com",
    "maldita.es",
    "newtral.es",
    "chequeado.com",
    "correctiv.org",
    "mimikama.org",
    "mimikama.at",
    "pagellapolitica.it",
    "facta.news",
    "stopfake.org",
    "tjekdet.dk",
    "faktisk.no",
    "demagog.org.pl",
    "teyit.org",
    "ellinikahoaxes.gr",
    "verificat.cat",
})
FACTCHECK_URL = re.compile(r"fact[\W_]*check|hoax[\W_-]*alert", re.I)

SOCIAL_DOMAINS = frozenset({
    "facebook.com",
    "fb.watch",
    "x.com",
    "twitter.com",
    "tiktok.com",
    "instagram.com",
    "reddit.com",
    "redd.it",
    "threads.net",
    "youtube.com",
    "youtu.be",
    "pinterest.com",
    "quora.com",
})

HIGH_QUALITY_DOMAINS = frozenset({
    "reuters.com",
    "apnews.com",
    "bbc.com",
    "bbc.co.uk",
    "npr.org",
    "pbs.org",
    "nytimes.com",
    "washingtonpost.com",
    "theguardian.com",
    "wsj.com",
    "ft.com",
    "economist.com",
    "bloomberg.com",
    "cbsnews.com",
    "nbcnews.com",
    "abcnews.go.com",
    "cnn.com",
    "usatoday.com",
    "latimes.com",
    "chicagotribune.com",
    "time.com",
    "theatlantic.com",
    "politico.com",
    "axios.com",
    "thehill.com",
    "aljazeera.com",
    "dw.com",
    "france24.com",
    "cbc.ca",
    "abc.net.au",
    "sky.com",
    "independent.co.uk",
    "telegraph.co.uk",
    "wikipedia.org",
    "britannica.com",
    "archive.org",
    "c-span.org",
    "who.int",
    "un.org",
})

ACCESS_CHALLENGE = re.compile(
    r"access denied|captcha|just a moment|attention required|sign in to continue|"
    r"before you continue|avant d['\u2019]acc[e\u00e9]der [a\u00e0] youtube|"
    r"avant de continuer|bevor sie (?:zu youtube )?weitergehen|"
    r"antes de (?:ir a youtube|continuar)|we use cookies and data|"
    r"nous utilisons des cookies|age-restricted adult content|"
    r"you['\u2019]ll need to log in|enable javascript|please verify you are a human",
    re.I,
)
YOUTUBE_FOOTER = re.compile(
    r"(?:about\s+press\s+copyright\s+contact\s+us\s+creators|"
    r"pr[e\u00e9]sentation\s+presse\s+droits\s+d['\u2019]auteur\s+nous\s+contacter|"
    r"[u\u00fc]ber\s+presse\s+urheberrecht|acerca\s+de\s+prensa\s+derechos\s+de\s+autor)",
    re.I,
)
PAGE_SHELL = re.compile(
    r"\b(?:this\s+post\s+is\s+only\s+available\s+in\s+the\s+x\s+app|"
    r"scan\s+to\s+get\s+app|sensitive\s+content|log\s+in|sign\s+in|sign\s+up|"
    r"post|youtube|msn|tiktok(?:\s*[-\u2013\u2014]\s*make\s+your\s+day)?)\b",
    re.I,
)
PLATFORM_PLACEHOLDER_NAMES = frozenset({
    "x", "twitter", "x (formerly twitter)", "youtube", "facebook", "tiktok", "instagram", "reddit",
})
QUERY_STOPWORDS = frozenset({
    "this", "that", "with", "from", "have", "will", "when", "what", "which", "where",
    "their", "there", "these", "those", "about", "after", "before", "being", "been",
    "were", "into", "over", "under", "they", "them", "then", "than", "also", "some",
    "video", "footage", "clip", "shows", "showing", "watch", "news",
})
SENTENCE_END = re.compile(r"[.!?][\"'\u201d\u2019)\]]*$")
CJK_CHARS = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
QUERY_FACTCHECK_WORDS = re.compile(r"\b(?:fact[\s_-]*check\w*|snopes|politifact|debunk\w*)\b", re.I)
WAYBACK_TARGET = re.compile(r"^/web/\d+\w*/(.+)$", re.I)

PAGE_HEADERS = {
    "User-Agent": BROWSER_USER_AGENT,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

QUERY_GENERATION_PROMPT = """Write 3 concise Google search queries to verify the supplied claim and video context.
Output only JSON matching {"queries": ["...", "...", "..."]}.

Rules:
- Each query must be 4 to 10 words focusing on key entities, event, location, date, or visible text/landmarks.
- Cover distinct angles: (1) core event/subject/action, (2) footage origin, date or location using video title/OCR/landmarks/transcript cues, (3) alternative wording or specific named entities.
- Never copy the whole claim verbatim if it exceeds 10 words.
- Do not use site: operators, quotation marks, or words like "fact check", "snopes", or "debunk".
"""
QUERIES_SCHEMA = {
    "type": "object",
    "properties": {
        "queries": {
            "type": "array",
            "items": {"type": "string", "minLength": 2, "maxLength": 120},
            "minItems": 1,
            "maxItems": MAX_QUERIES,
        }
    },
    "required": ["queries"],
    "additionalProperties": False,
}


def _host(url):
    try:
        return (urlsplit(str(url or "").strip()).hostname or "").lower().rstrip(".")
    except ValueError:
        return ""


def _host_matches(host, domains):
    return bool(host) and any(host == domain or host.endswith("." + domain) for domain in domains)


def _embedded_urls(url):
    text = str(url or "").strip()
    urls = [text]
    try:
        parsed = urlsplit(text)
    except ValueError:
        return urls
    if (parsed.hostname or "").lower().endswith("archive.org"):
        match = WAYBACK_TARGET.match(parsed.path or "")
        if match:
            target = match.group(1)
            urls.append(target if "://" in target else "https://" + target)
    for match in re.finditer(r"https?://", text[8:], re.I):
        urls.append(text[8 + match.start():])
    return urls


def is_factcheck_url(url):
    text = str(url or "")
    if FACTCHECK_URL.search(text):
        return True
    return any(_host_matches(_host(candidate), FACTCHECK_DOMAINS) for candidate in _embedded_urls(text))


def _is_social_url(url):
    return _host_matches(_host(url), SOCIAL_DOMAINS)


def _is_consent_or_login_url(url):
    try:
        parsed = urlsplit(str(url or "").strip())
    except ValueError:
        return False
    host = (parsed.hostname or "").lower()
    path = (parsed.path or "").lower()
    if host.startswith("consent."):
        return True
    return bool(re.search(r"/(?:login|signin|sign-in|i/flow/login|accounts/login)(?:/|$)", path))


def _allowed_url(url):
    return public_http_url(url) and not is_factcheck_url(url) and not _is_consent_or_login_url(url)


def _is_claim_review(nodes):
    return any("claimreview" in _node_types(node) for node in nodes)


def _canonical_post_key(url):
    if not url:
        return ""
    parts = urlsplit(str(url).strip())
    parts = parts._replace(netloc=re.sub(r":(?:80|443)$", "", parts.netloc))
    return canonical_source(normalize_social_url(urlunsplit(parts), resolve_redirects=False))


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
    if len(body) < 2500 and ACCESS_CHALLENGE.search(body[:600]):
        return False
    if YOUTUBE_FOOTER.search(body):
        stripped = YOUTUBE_FOOTER.sub(" ", body)
        stripped = re.sub(r"©\s*\d{4}\s*Google\s+LLC", " ", stripped, flags=re.I)
        if len(stripped.split()) < MIN_PASSAGE_WORDS:
            return False
    text = PAGE_SHELL.sub(" ", body)
    text = re.sub(
        r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|"
        r"Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\b",
        " ", text, flags=re.I,
    )
    tokens = re.findall(r"[^\W\d_]{2,}", text.casefold())
    return (
        (len(tokens) >= MIN_PASSAGE_WORDS and len(set(tokens)) >= 15)
        or len(CJK_CHARS.findall(text)) >= MIN_PASSAGE_CJK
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
    if _is_consent_or_login_url(url):
        return None
    response = session.get(url, headers=PAGE_HEADERS, timeout=20, allow_redirects=True, stream=True)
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
            if len(content) >= 5_000_000:
                break
        html = bytes(content[:5_000_000]).decode(getattr(response, "encoding", None) or "utf-8", errors="replace")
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
    if not all(_allowed_url(item) for item in source_urls) or _is_claim_review(nodes):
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
    access_challenge = bool(ACCESS_CHALLENGE.search(title))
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


def _clean_platform_metadata(metadata, sources):
    cleaned = {}
    for field, value in metadata.items():
        text = str(value).strip()
        if field in {"title", "description"} and ACCESS_CHALLENGE.search(text):
            continue
        if field == "uploader_name" and sources.get(field) == "html" and text.casefold() in PLATFORM_PLACEHOLDER_NAMES:
            continue
        if field == "uploader_profile":
            host = _host(text)
            if not public_http_url(text) or "." not in host or host.endswith(".undefined"):
                continue
        cleaned[field] = value
    return cleaned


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
    metadata = _clean_platform_metadata(metadata, sources)
    if (
        not metadata
        or not all(_allowed_url(raw[field]) for field in ("canonical_url", "webpage_url") if raw.get(field))
        or is_factcheck_url(metadata.get("uploader_profile"))
    ):
        return None
    related_urls = [raw[field] for field in ("canonical_url", "webpage_url") if raw.get(field)]
    return (
        metadata,
        {field: sources[field] for field in metadata if field in sources},
        raw.get("thumbnail_url"),
        related_urls,
    )


def _flatten_text(value):
    if isinstance(value, (list, tuple)):
        return " ".join(str(item).strip() for item in value if str(item or "").strip())
    if isinstance(value, dict):
        return " ".join(str(item).strip() for item in value.values() if str(item or "").strip())
    return str(value or "")


def _sanitize_query(value, max_words=MAX_QUERY_WORDS):
    text = _flatten_text(value)
    text = re.sub(r"\bsite:\S+", " ", text, flags=re.I)
    text = QUERY_FACTCHECK_WORDS.sub(" ", text)
    text = text.replace('"', " ").replace("'", " ")
    words = _clean(text, 300).split()
    return " ".join(words[:max_words])


def build_queries(payload, components, media):
    candidates = []
    for item in components[:2]:
        parts = [item.get(field) for field in ("subject", "action", "location", "time") if item.get(field)]
        candidates.append(" ".join(parts) if parts else item.get("text"))
    meta = payload.get("metadata") or {}
    analysis = media.get("analysis") or {}
    visual_clues = " ".join(
        part for part in (_flatten_text(analysis.get("ocr_text")), _flatten_text(analysis.get("landmarks"))) if part
    )
    candidates += [
        meta.get("title"),
        visual_clues,
        payload.get("claim"),
        analysis.get("scene_summary"),
        payload.get("transcript"),
    ]
    queries = []
    seen = set()
    for candidate in candidates:
        query = _sanitize_query(candidate)
        key = query.casefold()
        if query and key not in seen:
            seen.add(key)
            queries.append(query)
        if len(queries) == MAX_QUERIES:
            break
    return queries or [_sanitize_query(payload["claim"])]


def _generate_queries(runtime, payload, components, media, errors):
    fallback = build_queries(payload, components, media)
    if runtime is None:
        return fallback
    meta = payload.get("metadata") or {}
    analysis = media.get("analysis") or {}
    data = {
        "claim": payload["claim"],
        "components": [
            {k: c[k] for k in ("subject", "action", "time", "location", "attribution") if c.get(k)}
            for c in components[:3]
        ],
        "video_title": trim(meta.get("title"), 200) or None,
        "upload_date": meta.get("upload_date"),
        "ocr_text": analysis.get("ocr_text") or [],
        "landmarks": analysis.get("landmarks") or [],
        "scene_summary": trim(analysis.get("scene_summary"), 200) or None,
        "transcript_excerpt": trim(payload.get("transcript"), 300) or None,
    }
    try:
        generated = runtime.generate(
            QUERY_GENERATION_PROMPT,
            data,
            max_new_tokens=256,
            output_model=QUERIES_SCHEMA,
            external_knowledge=False,
        )
        raw_queries = generated.get("queries") if isinstance(generated, dict) else None
    except (ImportError, StopRun):
        raise
    except Exception as error:
        _error(errors, "retrieval.query", error)
        return fallback
    queries, seen = [], set()
    for item in [*(raw_queries or []), *fallback]:
        query = _sanitize_query(item)
        key = query.casefold()
        if query and key not in seen:
            seen.add(key)
            queries.append(query)
        if len(queries) == MAX_QUERIES:
            break
    return queries or fallback


def _bag(text, *, drop_stopwords=False):
    tokens = re.findall(r"[^\W\d_]{2,}|\d{4}", str(text or "").casefold())
    if drop_stopwords:
        tokens = [token for token in tokens if token not in QUERY_STOPWORDS]
    return Counter(tokens)


def _similarity(left, right):
    if not left or not right:
        return 0.0
    norm = math.sqrt(sum(v * v for v in left.values()) * sum(v * v for v in right.values()))
    return sum(count * right[word] for word, count in left.items()) / norm if norm else 0.0


def _extract_passage(body, snippet="", query="", *, window=RELEVANCE_WINDOW):
    body = _clean(body)
    if not body:
        return None
    words = body.split()
    cjk_count = len(CJK_CHARS.findall(body))
    if len(words) < MIN_PASSAGE_WORDS and cjk_count < MIN_PASSAGE_CJK:
        return None
    if len(words) <= 2 * window and len(body) <= 4000:
        return " ".join(words)
    if cjk_count >= MIN_PASSAGE_CJK and len(words) < 20:
        needle = _clean(snippet, 200) or _clean(query, 200)
        tokens = [t for t in re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]{2,}|\w{2,}", needle)]
        pos = next((body.find(token) for token in tokens if body.find(token) >= 0), 0)
        start = max(0, pos - 1000)
        return body[start : start + 2000].strip()

    sentences, start = [], 0
    for end, word in enumerate(words, 1):
        if SENTENCE_END.search(word) or (end - start) >= 40 or end == len(words):
            sentences.append((start, end))
            start = end
    target = _bag(snippet, drop_stopwords=True) or _bag(query, drop_stopwords=True)
    scored = [(_similarity(target, _bag(" ".join(words[s:e]), drop_stopwords=True)), -s, s, e) for s, e in sentences]
    best_sim, _, first, last = max(scored)
    if best_sim == 0.0 and query:
        fallback_target = _bag(query, drop_stopwords=True)
        _, _, first, last = max(
            (_similarity(fallback_target, _bag(" ".join(words[s:e]), drop_stopwords=True)), -s, s, e)
            for s, e in sentences
        )
    last = min(last, first + window)
    return " ".join(words[max(0, first - window) : last + window])


def _website_quality(url, page):
    host = _host(url)
    if _host_matches(host, SOCIAL_DOMAINS):
        return 0.15
    if (
        host.endswith((".gov", ".edu", ".mil", ".int"))
        or ".gov." in host
        or ".edu." in host
        or _host_matches(host, HIGH_QUALITY_DOMAINS)
    ):
        return 1.0
    if page.get("author") or page.get("published_at") or page.get("site_name"):
        return 0.7
    return 0.5


def _parse_iso_date(value):
    text = _date_value(value)
    if not text:
        return None
    try:
        return datetime.strptime(text, "%Y-%m-%d").date()
    except ValueError:
        return None


def _newness_score(pub_date, reference_date):
    pub = _parse_iso_date(pub_date)
    if pub is None:
        return 0.4
    ref = _parse_iso_date(reference_date)
    if ref is not None:
        years = abs((pub - ref).days) / 365.25
        return 1.0 / (1.0 + years / 2.0)
    today = datetime.now(timezone.utc).date()
    years = max(0.0, (today - pub).days / 365.25)
    return 1.0 / (1.0 + years / 5.0)


def _relevance_score(item, page, passage, claim_text):
    target = _bag(str(item.get("query") or "") + " " + str(claim_text or ""), drop_stopwords=True)
    candidate = _bag(str(page.get("title") or "") + " " + str(passage or ""), drop_stopwords=True)
    sim = _similarity(target, candidate)
    rank = max(1, int(item.get("rank") or 1))
    rank_prior = 1.0 / (1.0 + 0.15 * (rank - 1))
    return 0.7 * sim + 0.3 * rank_prior


def _score_result(item, page, passage, claim_text, reference_date):
    s_wq = _website_quality(page["canonical_url"], page)
    s_new = _newness_score(page.get("published_at") or item.get("date"), reference_date)
    s_rlv = _relevance_score(item, page, passage, claim_text)
    return round(0.25 * s_wq + 0.25 * s_new + 0.50 * s_rlv, 4)


def _fetch_pages(session, urls, fetched, errors):
    missing = {}
    for url in urls:
        key = _url_key(url)
        if key not in fetched:
            missing.setdefault(key, url)
    if not missing:
        return
    if type(session) is requests.Session:
        def load(target_url):
            return inspect_page(thread_session(BROWSER_USER_AGENT), target_url, require_body=True)

        with ThreadPoolExecutor(max_workers=min(8, len(missing))) as pool:
            futures = {key: pool.submit(load, target_url) for key, target_url in missing.items()}
            for key, future in futures.items():
                fetched[key] = None
                try:
                    fetched[key] = future.result()
                except ImportError:
                    raise
                except Exception as error:
                    _error(errors, "retrieval.page", error)
    else:
        for key, target_url in missing.items():
            fetched[key] = None
            try:
                fetched[key] = inspect_page(session, target_url, require_body=True)
            except ImportError:
                raise
            except Exception as error:
                _error(errors, "retrieval.page", error)


def _add_retrieved_page(store, page, passage, *, archive_urls, retrieval_score=None, query=None):
    source = page["source"]
    if source not in archive_urls and not page.get("published_at"):
        archive_urls.append(source)
    observation = passage
    for label, field in (
        ("Page author", "author"),
        ("Site name", "site_name"),
        ("Publication date (not capture date)", "published_at"),
    ):
        if page.get(field):
            observation += "\n" + label + ": " + str(page[field])
    extra = {}
    if retrieval_score is not None:
        extra["retrieval_score"] = retrieval_score
    if query is not None:
        extra["query"] = query
    return store.add(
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
        **extra,
    )


def collect_evidence(payload, components, media, store, errors, work_dir, runtime=None):
    from dotenv import load_dotenv

    load_dotenv()
    provider, search = text_search(num=MAX_LINKS)
    vision_key = os.environ.get("GOOGLE_CLOUD_VISION_API_KEY")
    session = requests.Session()
    session.headers["User-Agent"] = "eTRUE-verification/1.0"
    fetched = {}
    kept_pages = set()
    kept_snippets = set()
    archive_urls = []
    thumbnail = None
    post_keys = set()
    reference_date = (payload.get("metadata") or {}).get("upload_date")

    def is_post_url(url):
        if not url or not post_keys:
            return False
        return (
            _canonical_post_key(url) in post_keys
            or canonical_source(url) in post_keys
        )

    def page_matches_post(page):
        return any(
            is_post_url(page.get(field))
            for field in ("original_url", "final_url", "canonical_url", "source")
        )

    try:
        post_url = payload.get("post_url")
        if post_url and _allowed_url(post_url):
            post_keys.update({_canonical_post_key(post_url), canonical_source(post_url)})
            archive_urls.insert(0, post_url)
            found = _platform_metadata(post_url, session, errors)
            if found:
                metadata, field_sources, thumbnail_url, related_urls = found
                for url in related_urls:
                    post_keys.update({_canonical_post_key(url), canonical_source(url)})
                reference_date = reference_date or metadata.get("upload_date")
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

        queries = _generate_queries(runtime, payload, components, media, errors)
        for query in queries:
            try:
                results = search(session, query)
            except (ImportError, StopRun):
                raise
            except Exception as error:
                _error(errors, "retrieval.search", error)
                continue
            allowed = [item for item in (results or []) if _allowed_url(item.get("url"))]
            to_fetch = [
                item["url"] for item in allowed
                if not _is_social_url(item["url"]) and not is_post_url(item["url"])
            ]
            _fetch_pages(session, to_fetch, fetched, errors)

            scored_pages, fallback_snippets = [], []
            seen_in_query = set()
            for item in allowed:
                url = item["url"]
                key = _url_key(url)
                if key in seen_in_query:
                    continue
                seen_in_query.add(key)
                observation = _clean(
                    " ".join(str(item.get(field) or "") for field in ("title", "description")),
                    1000,
                )
                page = None if (_is_social_url(url) or is_post_url(url)) else fetched.get(key)
                if page and (_is_social_url(page["canonical_url"]) or page_matches_post(page)):
                    page = None
                passage = (
                    _extract_passage(page["body"], item.get("description") or "", query)
                    if page else None
                )
                if page and passage:
                    score = _score_result(item, page, passage, payload["claim"], reference_date)
                    scored_pages.append((score, item, page, passage, observation))
                elif observation:
                    fallback_snippets.append((item, observation))

            scored_pages.sort(key=lambda row: (-row[0], int(row[1].get("rank") or 99), row[2]["source"]))
            kept_for_query = 0
            for score, item, page, passage, observation in scored_pages:
                if kept_for_query >= MAX_EVIDENCES_PER_QUERY:
                    break
                source = page["source"]
                if source in kept_pages:
                    continue
                kept_pages.add(source)
                kept_for_query += 1
                _add_retrieved_page(
                    store, page, passage,
                    archive_urls=archive_urls, retrieval_score=score, query=query,
                )
                if observation:
                    kept_snippets.add(source)
                    store.add(
                        "search_candidate",
                        source,
                        observation,
                        method=provider.split()[0].lower(),
                        verified=False,
                        query=query,
                        rank=item.get("rank"),
                        canonical_url=page["canonical_url"],
                    )

            snippets_for_query = 0
            for item, observation in fallback_snippets:
                if snippets_for_query >= MAX_SNIPPETS_PER_QUERY:
                    break
                source = _url_key(item["url"])
                if source in kept_snippets or source in kept_pages:
                    continue
                kept_snippets.add(source)
                snippets_for_query += 1
                store.add(
                    "search_candidate",
                    source,
                    observation,
                    method=provider.split()[0].lower(),
                    verified=False,
                    query=query,
                    rank=item.get("rank"),
                    canonical_url=item["url"],
                )

        images = [thumbnail] if thumbnail else []
        images += select_keyframes([Path(frame) for frame in media.get("frames") or []], 3 - len(images))
        if vision_key and images:
            try:
                image_search = google_image_matches(session, vision_key, images)
                for message in image_search.get("errors") or []:
                    _error(errors, "retrieval.image", message)
                matched_pages = [
                    item for item in (image_search.get("pages") or [])
                    if _allowed_url(item.get("url"))
                    and set(item.get("match_types") or ()) & {"full", "partial"}
                ]
                image_urls_to_fetch = [
                    item["url"] for item in matched_pages
                    if not _is_social_url(item["url"]) and not is_post_url(item["url"])
                ][:4]
                _fetch_pages(session, image_urls_to_fetch, fetched, errors)
                for item in matched_pages:
                    url = item["url"]
                    key = _url_key(url)
                    page = None if (_is_social_url(url) or is_post_url(url)) else fetched.get(key)
                    if page and (_is_social_url(page["canonical_url"]) or page_matches_post(page)):
                        page = None
                    if page:
                        passage = _extract_passage(page["body"], item.get("title") or "", payload["claim"])
                        if passage and page["source"] not in kept_pages:
                            kept_pages.add(page["source"])
                            _add_retrieved_page(
                                store, page, passage,
                                archive_urls=archive_urls, retrieval_score=0.85,
                            )
                    store.add(
                        "image_candidate",
                        page["source"] if page else key,
                        _clean(item.get("title"), 1000)
                        or "Page containing an image matching a supplied keyframe.",
                        method="google_vision",
                        verified=False,
                        matched_frames=item.get("matched_frames") or [],
                        match_types=item.get("match_types") or [],
                        match_count=item.get("match_count"),
                        image_urls=[
                            image_url
                            for image_url in item.get("image_urls") or []
                            if _allowed_url(image_url)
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
        {"category": "claim", "text": c["text"], "source": c["id"],
         "known": [c["location"]] if c.get("location") else (), "support_group": "claim"}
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
    claimed_folded = {name.casefold() for name in claimed_names}
    rows = {}
    for candidate in selected:
        if "claim" in candidate["sources"]:
            context = claimed_names
        else:
            groups = set(candidate.get("support_groups") or ()) - {"claim"}
            context = [
                other["name"] for other in candidates
                if other["name"].casefold() != candidate["name"].casefold()
                and other["name"].casefold() not in claimed_folded
                and (set(other.get("support_groups") or ()) & groups)
            ]
        result = geocode(candidate["name"], session, context=context)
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
