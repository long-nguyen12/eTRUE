import re
from urllib.parse import parse_qs, unquote, urlsplit

from utils.cache import cached
from utils.json_ld import fetch_page_metadata, filled, public_http_url
from utils.social_url import normalize_social_url
from utils.ytdlp import extract_info, has_video_stream, metadata_from_info


CORE_METADATA_FIELDS = (
    "title",
    "description",
    "uploader_name",
    "uploader_profile",
    "upload_date",
)

# Verification field that each core platform-metadata field fills.
METADATA_FIELD_PATHS = {
    "uploader_name": "source.uploader_name",
    "uploader_profile": "source.uploader_profile",
    "upload_date": "date.video_upload_date",
    "title": "motivation.original_caption",
    "description": "motivation.original_description",
}

# yt-dlp/HTML failures that will not change on a retry, so caching them is safe.
# Status codes need word boundaries: tweet and post IDs often contain "404".
PERMANENT_ERROR = re.compile(
    r"unavailable|removed|private|not found|\b40[134]\b|\b410\b|does not exist|"
    r"suspended|terminated|no video formats|unsupported url",
    re.IGNORECASE,
)

# Network, server and rate-limit failures that a later run may not hit again.
TRANSIENT_ERROR = re.compile(
    r"timed? ?out|too many requests|rate.?limit|temporar|"
    r"HTTP Error (?:429|5\d\d)|\b(?:429|5\d\d) (?:Client |Server )?Error|"
    r"connection (?:reset|refused|aborted|broken)|remote end closed|max retries exceeded|"
    r"name resolution|getaddrinfo|not a bot",
    re.IGNORECASE,
)


def metadata_status(metadata):
    count = sum(filled((metadata or {}).get(field)) for field in CORE_METADATA_FIELDS)
    if count == len(CORE_METADATA_FIELDS):
        return "complete"
    return "partial" if count else "missing"


def has_usable_metadata(metadata, url=None):
    """Require an identifiable uploader and meaningful title or description."""
    metadata = metadata or {}
    values = {field: str(metadata.get(field) or "").strip() for field in CORE_METADATA_FIELDS}
    placeholders = {"", "unknown", "none", "null", "n/a", "na", "untitled", "video"}
    try:
        parsed = urlsplit(url or metadata.get("webpage_url") or "")
    except ValueError:
        return False
    filename = unquote(parsed.path).rstrip("/").rsplit("/", 1)[-1].casefold()
    generated_titles = {filename, filename.rsplit(".", 1)[0]}
    generated_titles.update(value.casefold() for value in parse_qs(parsed.query).get("v", []))
    content = any(
        values[field].casefold() not in placeholders | generated_titles
        and not values[field].isnumeric()
        and not public_http_url(values[field])
        for field in ("title", "description")
    )
    profile = values["uploader_profile"]
    page_urls = {str(value or "").rstrip("/") for value in (url, metadata.get("webpage_url"))}
    name = values["uploader_name"].casefold()
    site_name = str(metadata.get("site_name") or "").strip().casefold()
    authors = {str(metadata.get(field) or "").strip().casefold() for field in ("author", "publisher")}
    source = (
        name not in placeholders and (name != site_name or name in authors)
        or public_http_url(profile) and profile.rstrip("/") not in page_urls
    )
    return content and source


def extract_html(result, session):
    """Use page metadata when yt-dlp cannot find a video or usable metadata."""
    try:
        page = fetch_page_metadata(session, result["url"])
        if metadata_status(page) == "missing":
            raise ValueError("HTML extraction returned no usable metadata")
        for field, value in page.items():
            if not filled(result["metadata"].get(field)) and filled(value):
                result["metadata"][field] = value
                if field in CORE_METADATA_FIELDS:
                    result["field_sources"][field] = "html"
        # Replace a generated yt-dlp title if the merged metadata is still weak.
        if not has_usable_metadata(result["metadata"], result["url"]) and filled(page.get("title")):
            result["metadata"]["title"] = page["title"]
            result["field_sources"]["title"] = "html"
        # HTML may also replace non-empty placeholders such as an unknown uploader.
        candidate = {**result["metadata"], **page}
        if not has_usable_metadata(result["metadata"], result["url"]) and has_usable_metadata(candidate, result["url"]):
            result["metadata"] = candidate
            for field in CORE_METADATA_FIELDS:
                if filled(page.get(field)):
                    result["field_sources"][field] = "html"
        if has_usable_metadata(result["metadata"], result["url"]):
            result["video"] = {"decision": "keep", "reason": "html_metadata_found", "error": None}
        else:
            result["video"] = {"decision": "discard", "reason": "insufficient_metadata", "error": None}
    except ImportError:
        raise
    except Exception as error:
        message = re.sub(r"\s+", " ", str(error)).strip()[:500]
        result["errors"].append({"provider": "html", "message": message})
        result["video"] = {"decision": "discard", "reason": "html_extraction_failed", "error": message}

    # Discard only on definitive failures; a network or rate-limit error leaves the record inconclusive.
    transient = next(
        (error["message"] for error in result["errors"] if TRANSIENT_ERROR.search(error.get("message") or "")),
        None,
    )
    if result["video"]["decision"] == "discard" and transient:
        result["video"] = {"decision": "unknown", "reason": "transient_error", "error": transient}

    result["metadata_status"] = metadata_status(result["metadata"])
    result["missing_fields"] = [
        field for field in CORE_METADATA_FIELDS if not filled(result["metadata"].get(field))
    ]
    return result


def _cacheable_extraction(result):
    messages = [error.get("message") or "" for error in result["errors"]]
    return all(PERMANENT_ERROR.search(message) and not TRANSIENT_ERROR.search(message) for message in messages)


def extract_media(url, session, cookie_file=None, *, html_fallback=True):
    """Extract platform metadata, reusing cached results when the cache is enabled."""
    return cached(
        "media",
        {"url": url, "html_fallback": html_fallback, "cookies": bool(cookie_file)},
        lambda: _extract_media(url, session, cookie_file, html_fallback=html_fallback),
        keep=_cacheable_extraction,
    )


def _extract_media(url, session, cookie_file=None, *, html_fallback=True):
    try:
        normalized_url = normalize_social_url(url)["url"]
    except ValueError:
        normalized_url = str(url or "").strip()
    result = {
        "url": normalized_url or None,
        "metadata": {},
        "field_sources": {},
        "errors": [],
        "yt_dlp_success": False,
        "has_video": False,
    }
    if not normalized_url:
        result["video"] = {"decision": "discard", "reason": "missing_url", "error": None}
    elif not public_http_url(normalized_url):
        result["video"] = {"decision": "discard", "reason": "invalid_url", "error": None}
    else:
        try:
            info = extract_info(normalized_url, cookie_file)
            if not isinstance(info, dict) or not info:
                raise ValueError("yt-dlp returned no extraction result")
            result["yt_dlp_success"] = True
            result["metadata"] = metadata_from_info(info, normalized_url)
            result["field_sources"] = {
                field: "yt_dlp"
                for field in CORE_METADATA_FIELDS
                if filled(result["metadata"].get(field))
            }
            result["has_video"] = has_video_stream(info)
            if result["has_video"] and has_usable_metadata(result["metadata"], normalized_url):
                result["video"] = {"decision": "keep", "reason": "yt_dlp_metadata_found", "error": None}
            elif result["has_video"]:
                reason = "missing_metadata" if metadata_status(result["metadata"]) == "missing" else "insufficient_metadata"
                result["video"] = {"decision": "unknown", "reason": reason, "error": None}
            else:
                result["video"] = {"decision": "unknown", "reason": "no_video_format", "error": None}
        except ImportError:
            # Without yt-dlp every URL would silently fall back to HTML.
            raise
        except Exception as error:
            message = re.sub(r"\s+", " ", str(error)).strip()[:500]
            result["errors"].append({"provider": "yt_dlp", "message": message})
            result["video"] = {"decision": "unknown", "reason": "probe_failed", "error": message}

        if html_fallback and result["video"]["decision"] != "keep":
            extract_html(result, session)

    result["metadata_status"] = metadata_status(result["metadata"])
    result["missing_fields"] = [
        field for field in CORE_METADATA_FIELDS if not filled(result["metadata"].get(field))
    ]
    return result
