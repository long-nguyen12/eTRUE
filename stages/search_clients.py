import base64
import hashlib
import logging
import os
import re
import threading
from html import unescape

from utils.cache import cached
from utils.errors import StopRun
from utils.files import trim
from utils.http import request
from utils.records import evenly_spaced

log = logging.getLogger("etrue")

# Text-search queries per claim, for every stage and pipeline that searches.
MAX_QUERIES = 3

BRAVE_URL = "https://api.search.brave.com/res/v1/web/search"
SERPER_URL = "https://google.serper.dev/search"
GOOGLE_VISION_URL = "https://vision.googleapis.com/v1/images:annotate"


class SearchQuotaExceeded(StopRun):
    pass


def check_api_key(provider, variable, response):
    if response.status_code not in (400, 401, 402, 403):
        return
    try:
        message = str((response.json() or {}).get("message") or "")
    except ValueError:
        message = ""
    message = message or (getattr(response, "text", "") or "")[:200]
    exhausted = response.status_code == 400 and re.search(r"credit|quota", message, re.I)
    if response.status_code in (401, 402, 403) or exhausted:
        raise SearchQuotaExceeded(
            f"{provider} rejected the API key (HTTP {response.status_code}: {message.strip()}). "
            f"Its credits are used up or it is invalid: put a new key in {variable} (.env) "
            "and continue with --resume."
        )


def api_keys(variable):
    # One key, or several separated by commas: SERPER_API_KEY=key1,key2,key3
    return list(dict.fromkeys(key.strip() for key in os.environ.get(variable, "").split(",") if key.strip()))


class KeyRing:
    # Keys used in order. A key that the API rejects (credits used up, or invalid) is skipped for
    # the rest of the process; the run stops only when every key has been rejected.

    def __init__(self, provider, variable, keys):
        self.provider, self.variable, self.keys = provider, variable, keys
        self.index = 0
        self.last_error = None
        self.lock = threading.Lock()

    def current(self):
        with self.lock:
            if self.index >= len(self.keys):
                raise SearchQuotaExceeded(
                    f"{self.provider} rejected every key in {self.variable} ({len(self.keys)}). "
                    f"Last error: {self.last_error}"
                )
            return self.index, self.keys[self.index]

    def reject(self, index, error, status):
        with self.lock:
            if index != self.index:
                return  # a parallel request already moved past this key
            self.index += 1
            self.last_error = error
            if self.index < len(self.keys):
                log.warning(
                    "%s key %d of %d was rejected (HTTP %s); switching to key %d",
                    self.provider, index + 1, len(self.keys), status, self.index + 1,
                )


_KEY_RINGS = {}
_KEY_RINGS_LOCK = threading.Lock()


def key_ring(provider, variable, keys):
    # One ring per key list, so every caller in the process (one per record in the verifier)
    # skips a key that another caller found rejected.
    with _KEY_RINGS_LOCK:
        return _KEY_RINGS.setdefault((variable, tuple(keys)), KeyRing(provider, variable, keys))


def brave_results(session, api_key, query):
    return cached("brave", query, lambda: _brave_results(session, api_key, query))


def _brave_results(session, api_key, query):
    response = request(
        session,
        "GET",
        BRAVE_URL,
        provider="brave",
        headers={"Accept": "application/json", "X-Subscription-Token": api_key},
        params={"q": query, "count": 5},
        timeout=20,
    )
    check_api_key("Brave Search", "BRAVE_SEARCH_API_KEY", response)
    response.raise_for_status()
    results = []
    for rank, item in enumerate(
        (response.json().get("web") or {}).get("results") or [], 1
    ):
        if item.get("url"):
            results.append(
                {
                    "url": item["url"],
                    "title": trim(item.get("title"), 300),
                    "description": trim(item.get("description"), 500),
                    "rank": rank,
                    "query": query,
                }
            )
    return results


def serper_results(session, keys, query):
    return cached("serper", query, lambda: _serper_results(session, keys, query))


def _serper_results(session, keys, query):
    while True:
        index, api_key = keys.current()
        response = request(
            session,
            "POST",
            SERPER_URL,
            provider="serper",
            headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
            json={"q": query, "num": 5},
            timeout=20,
        )
        try:
            check_api_key("Serper", "SERPER_API_KEY", response)
            break
        except SearchQuotaExceeded as error:
            keys.reject(index, error, response.status_code)
    response.raise_for_status()
    results = []
    for rank, item in enumerate((response.json().get("organic") or [])[:5], 1):
        if item.get("link"):
            results.append(
                {
                    "url": item["link"],
                    "title": trim(item.get("title"), 300),
                    "description": trim(item.get("snippet"), 500),
                    "rank": item.get("position") or rank,
                    "query": query,
                }
            )
    return results


def text_search():
    serper_keys = api_keys("SERPER_API_KEY")
    if serper_keys:
        keys = key_ring("Serper", "SERPER_API_KEY", serper_keys)
        return "Serper", lambda session, query: serper_results(session, keys, query)
    brave_key = os.environ.get("BRAVE_SEARCH_API_KEY")
    if brave_key:
        return "Brave Search", lambda session, query: brave_results(session, brave_key, query)
    raise RuntimeError("No text-search API key: set SERPER_API_KEY (or BRAVE_SEARCH_API_KEY)")


def select_keyframes(frames, maximum=3):
    return evenly_spaced(frames, maximum)


def clean_html_text(value, length):
    text = re.sub(r"<[^>]+>", " ", unescape(str(value or "")))
    return trim(re.sub(r"\s+", " ", text), length)


def frame_name(frame, source):
    if source and frame.is_relative_to(source):
        return frame.relative_to(source).as_posix()
    return frame.name


def add_image_match(matches, item, matched_frame):
    url = item.get("url")
    if not url:
        return
    match = matches.setdefault(url, {"url": url, "matched_frames": []})
    if matched_frame not in match["matched_frames"]:
        match["matched_frames"].append(matched_frame)
    score = item.get("score")
    if isinstance(score, (int, float)) and score > match.get("score", -1):
        match["score"] = score


def image_match_list(matches):
    return sorted(
        matches.values(),
        key=lambda item: (-item.get("score", 0), item["url"]),
    )


def google_image_matches(session, api_key, frames, source=None):
    if hasattr(frames, "read_bytes"):
        frames = [frames]
    else:
        frames = list(frames)
    names = [frame_name(frame, source) for frame in frames]
    contents = [frame.read_bytes() for frame in frames]
    key = [[name, hashlib.sha256(content).hexdigest()] for name, content in zip(names, contents)]
    return cached(
        "google_vision",
        key,
        lambda: _google_image_matches(session, api_key, names, contents),
        keep=lambda result: not result["errors"],
    )


def _google_image_matches(session, api_key, names, contents):
    response = request(
        session,
        "POST",
        GOOGLE_VISION_URL,
        # A header keeps the key out of error messages stored in sidecars.
        headers={"X-Goog-Api-Key": api_key},
        json={
            "requests": [
                {
                    "image": {"content": base64.b64encode(content).decode("ascii")},
                    "features": [{"type": "WEB_DETECTION", "maxResults": 10}],
                }
                for content in contents
            ]
        },
        timeout=30,
    )
    # A rejected key or disabled billing stops the run, as for Serper (B2).
    check_api_key("Google Vision", "GOOGLE_CLOUD_VISION_API_KEY", response)
    response.raise_for_status()
    annotations = response.json().get("responses") or []
    pages = {}
    entities = {}
    labels = {}
    errors = []

    for index, matched_frame in enumerate(names):
        annotation = annotations[index] if index < len(annotations) else {}
        if annotation.get("error"):
            message = annotation["error"].get("message") or str(annotation["error"])
            errors.append(matched_frame + ": " + message)
            continue
        if index >= len(annotations):
            errors.append(matched_frame + ": Google Vision returned no response")
            continue

        web = annotation.get("webDetection") or {}
        for item in web.get("webEntities") or []:
            description = clean_html_text(item.get("description"), 300)
            key = item.get("entityId") or description.casefold()
            if not key:
                continue
            entity = entities.setdefault(
                key,
                {
                    "entity_id": item.get("entityId"),
                    "description": description,
                    "matched_frames": [],
                },
            )
            if matched_frame not in entity["matched_frames"]:
                entity["matched_frames"].append(matched_frame)
            score = item.get("score")
            if isinstance(score, (int, float)) and score > entity.get("score", -1):
                entity["score"] = score

        for item in web.get("bestGuessLabels") or []:
            label = clean_html_text(item.get("label"), 300)
            key = (label.casefold(), item.get("languageCode"))
            if not label:
                continue
            value = labels.setdefault(
                key,
                {
                    "label": label,
                    "language_code": item.get("languageCode"),
                    "matched_frames": [],
                },
            )
            if matched_frame not in value["matched_frames"]:
                value["matched_frames"].append(matched_frame)

        for item in web.get("pagesWithMatchingImages") or []:
            url = item.get("url")
            if not url:
                continue
            page = pages.setdefault(
                url,
                {
                    "url": url,
                    "title": "",
                    "match_types": [],
                    "matched_frames": [],
                    "_full_images": {},
                    "_partial_images": {},
                },
            )
            title = clean_html_text(item.get("pageTitle"), 300)
            if title and not page["title"]:
                page["title"] = title
            if matched_frame not in page["matched_frames"]:
                page["matched_frames"].append(matched_frame)
            for match_type, field, target in (
                ("full", "fullMatchingImages", page["_full_images"]),
                ("partial", "partialMatchingImages", page["_partial_images"]),
            ):
                images = item.get(field) or []
                if images and match_type not in page["match_types"]:
                    page["match_types"].append(match_type)
                for image in images:
                    add_image_match(target, image, matched_frame)

    normalized_pages = []
    for page in pages.values():
        full_images = image_match_list(page.pop("_full_images"))
        partial_images = image_match_list(page.pop("_partial_images"))
        page["match_types"] = [
            match_type
            for match_type in ("full", "partial")
            if match_type in page["match_types"]
        ] or ["unspecified"]
        page["full_images"] = full_images
        page["partial_images"] = partial_images
        page["image_urls"] = list(
            dict.fromkeys(item["url"] for item in full_images + partial_images)
        )
        page["match_count"] = len(page["matched_frames"])
        normalized_pages.append(page)
    normalized_pages.sort(
        key=lambda page: (
            0 if "full" in page["match_types"] else 1,
            -page["match_count"],
            page["url"],
        )
    )
    for rank, page in enumerate(normalized_pages, 1):
        page["rank"] = rank

    return {
        "frames": names,
        "pages": normalized_pages[:10],
        "web_entities": sorted(
            entities.values(),
            key=lambda item: (-item.get("score", 0), item.get("description") or ""),
        ),
        "best_guess_labels": list(labels.values()),
        "errors": errors,
    }
