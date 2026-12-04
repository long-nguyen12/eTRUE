from datetime import datetime
import re
import threading
import time
from urllib.parse import urlsplit

import requests

from pillars.source import get_platform_source
from stages.runner import each_record, run_records
from utils.cache import cached
from utils.evidence import add_evidence, remove_evidence_type
from utils.errors import optional_result
from utils.files import now
from utils.http import request, thread_session
from utils.json_ld import public_http_url
from utils.media_metadata import CORE_METADATA_FIELDS, METADATA_FIELD_PATHS, extract_media
from utils.records import normalize_date, normalize_platform
from utils.social_url import FACEBOOK_HOSTS, X_HOSTS, normalize_social_url
from utils.ytdlp import cookie_file_from_env


class WaybackUnavailable(RuntimeError):
    pass


class _CircuitBreaker:
    def __init__(self, limit, cooldown):
        self.limit, self.cooldown = limit, cooldown
        self.failures = 0
        self.open_until = 0.0
        self.lock = threading.Lock()

    def check(self):
        with self.lock:
            if time.monotonic() < self.open_until:
                raise WaybackUnavailable(
                    f"Wayback skipped after {self.failures} consecutive failed calls; rerun the stage later"
                )

    def record(self, success):
        with self.lock:
            if success:
                self.failures, self.open_until = 0, 0.0
                return
            self.failures += 1
            if self.failures >= self.limit:
                self.open_until = time.monotonic() + self.cooldown


WAYBACK_BREAKER = _CircuitBreaker(limit=10, cooldown=300)


def wayback_earliest(url, session):
    url = normalize_social_url(url)
    return cached("wayback", url, lambda: _wayback_earliest(url, session))


def archive_fallback_url(original_url):
    # Wayback seldom holds the normalized X and Facebook URLs (x.com/i/web/status/<id>,
    # facebook.com/watch/?v=<id>) but often holds the post URL that TRUE gives (B1).
    url = str(original_url or "").strip()
    parts = urlsplit(url)
    host = (parts.hostname or "").removeprefix("www.")
    status = re.match(r"/([^/]+)/status(?:es)?/(\d+)", parts.path)
    if host in X_HOSTS and status and status.group(1) != "i":
        return f"https://twitter.com/{status.group(1)}/status/{status.group(2)}"
    return url if host in FACEBOOK_HOSTS else None


def _wayback_earliest(url, session):
    WAYBACK_BREAKER.check()
    try:
        response = request(
            session,
            "GET",
            "https://web.archive.org/cdx/search/cdx",
            provider="wayback",
            params={
                "url": url,
                "output": "json",
                "fl": "timestamp,original,statuscode",
                "filter": "statuscode:200",
                "limit": 1,
                "from": 1990,
            },
            timeout=20,
        )
    except (requests.ConnectionError, requests.Timeout):
        WAYBACK_BREAKER.record(False)
        raise
    # Rate limits and server errors (after request()'s retries) mean the service is failing.
    WAYBACK_BREAKER.record(response.status_code != 429 and response.status_code < 500)
    response.raise_for_status()
    rows = response.json()
    if len(rows) < 2:
        return None
    timestamp, original, status = rows[1]
    return {
        "date": datetime.strptime(timestamp[:8], "%Y%m%d").date().isoformat(),
        "url": original,
        "snapshot_url": "https://web.archive.org/web/" + timestamp + "/" + original,
        "status_code": status,
    }


def restore_true_metadata(record, extra):
    video = record["data"].get("video_information") or {}
    platform = normalize_platform(
        (extra.get("normalized_video_information") or {}).get("platform")
        or video.get("platform")
    )
    official_source = get_platform_source(platform)
    extra["source"]["uploader_name"] = official_source["name"] if official_source else None
    extra["source"]["uploader_profile"] = None
    extra["date"]["video_upload_date"] = normalize_date(video.get("video_date"))
    extra["motivation"]["original_caption"] = video.get("video_headline")
    extra["motivation"]["original_description"] = video.get("video_description")


def extract_uploader_from_url(url):
    parsed = urlsplit(str(url or "").strip())
    host = (parsed.hostname or "").lower()
    parts = [part for part in parsed.path.split("/") if part]
    if not parts or parsed.scheme not in {"http", "https"}:
        return None, None
    if host == "youtube.com" or host.endswith(".youtube.com"):
        handle = re.match(r"^/@([^/]+)(?:/|$)", parsed.path)
        if handle:
            name = handle.group(1)
            return name, "https://www.youtube.com/@" + name
        channel = re.match(r"^/(channel|user|c)/([^/]+)(?:/|$)", parsed.path)
        if channel:
            return channel.group(2), "https://www.youtube.com/" + channel.group(1) + "/" + channel.group(2)
    if host == "facebook.com" or host.endswith(".facebook.com"):
        if parts[0].lower() not in {
            "video", "videos", "watch", "reel", "share", "groups", "pages",
            "plugins", "login", "profile.php", "story.php", "permalink.php", "l.php",
        }:
            return parts[0], "https://www.facebook.com/" + parts[0]
    if host in {"twitter.com", "x.com"} or host.endswith((".twitter.com", ".x.com")):
        if parts[0].lower() not in {"i", "status", "intent", "share", "home", "search", "explore", "hashtag", "login"}:
            return "@" + parts[0], "https://x.com/" + parts[0]
    return None, None


def apply_metadata(extra, extraction, retrieved_at, source, original_url=None):
    remove_evidence_type(extra, "platform_metadata")
    remove_evidence_type(extra, "uploader_url_pattern")
    metadata = extraction["metadata"]
    for field, path in METADATA_FIELD_PATHS.items():
        if metadata.get(field):
            pillar, name = path.split(".")
            extra[pillar][name] = metadata[field]

    add_evidence(
        extra,
        "platform_metadata",
        source,
        "Platform metadata retrieved for the available fields.",
        fields=[METADATA_FIELD_PATHS[field] for field in CORE_METADATA_FIELDS if metadata.get(field)],
        retrieved_at=retrieved_at,
        metadata=metadata,
        field_sources=extraction["field_sources"],
        missing_fields=extraction["missing_fields"],
        errors=extraction["errors"],
    )

    uploader_url = original_url or extraction.get("url") or source
    uploader_name, uploader_profile = extract_uploader_from_url(uploader_url)
    inferred_fields = []
    for field, value in (("uploader_name", uploader_name), ("uploader_profile", uploader_profile)):
        if value and not extra["source"].get(field):
            extra["source"][field] = value
            inferred_fields.append(METADATA_FIELD_PATHS[field])
    if inferred_fields:
        add_evidence(
            extra,
            "uploader_url_pattern",
            uploader_url,
            "Uploader account identifier inferred from the video URL path.",
            fields=inferred_fields,
            retrieved_at=retrieved_at,
        )


def apply_archive(extra, archive, retrieved_at):
    provenance = extra["provenance"]
    if not provenance.get("earliest_known_date") or archive["date"] < provenance["earliest_known_date"]:
        provenance["earliest_known_date"] = archive["date"]
        provenance["earliest_known_url"] = archive["url"]
    add_evidence(
        extra,
        "archive_record",
        archive["snapshot_url"],
        "Earliest successful Wayback snapshot for the video URL.",
        fields=(
            "provenance.earliest_known_url",
            "provenance.earliest_known_date",
            "date.earliest_online_date",
        ),
        retrieved_at=retrieved_at,
        archive=archive,
    )
    current = extra["date"].get("earliest_online_date")
    extra["date"]["earliest_online_date"] = min(date for date in (current, archive["date"]) if date)


THUMBNAIL_TYPES = {"image/jpeg": ".jpg", "image/jpg": ".jpg", "image/png": ".png", "image/webp": ".webp"}


def save_thumbnail(url, session, directory):
    response = request(session, "GET", url, timeout=20)
    response.raise_for_status()
    content_type = (response.headers.get("Content-Type") or "").split(";")[0].strip().lower()
    if content_type not in THUMBNAIL_TYPES:
        raise ValueError("not a JPEG, PNG or WebP image (" + (content_type or "no content type") + ")")
    path = directory / ("thumbnail" + THUMBNAIL_TYPES[content_type])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(response.content)
    return path


def enrich_record(record, extra, cookie_file, output):
    original_url = (record["data"].get("video_information") or {}).get("video_url")
    url = normalize_social_url(original_url)
    retrieved_at = now()
    session = thread_session()
    extraction = extract_media(url, session, cookie_file)
    archive_errors = []
    archive = (
        optional_result(archive_errors, "wayback", lambda: wayback_earliest(url, session))
        if public_http_url(url)
        else None
    )
    fallback = archive_fallback_url(original_url)
    if archive is None and not archive_errors and fallback and fallback != url and public_http_url(fallback):
        archive = optional_result(
            archive_errors,
            "wayback",
            lambda: cached("wayback", fallback, lambda: _wayback_earliest(fallback, session)),
        )
        if archive:
            # A capture of this same post: provenance compares it with the record's video URL,
            # which is the URL that TRUE gives.
            archive = {**archive, "url": original_url}
    # Downloaded now because Instagram, TikTok and Facebook thumbnail URLs expire.
    thumbnail_url = extraction["metadata"].get("thumbnail_url")
    thumbnail_errors = []
    thumbnail = (
        optional_result(
            thumbnail_errors,
            "thumbnail",
            lambda: save_thumbnail(thumbnail_url, session, output / "thumbnails" / record["claim_id"]),
        )
        if thumbnail_url
        else None
    )

    errors = list(extraction["errors"])
    errors.extend(
        {"provider": "wayback", "message": message.split(": ", 1)[-1][:500]}
        for message in archive_errors
    )
    errors.extend(
        {"provider": "thumbnail", "message": message.split(": ", 1)[-1][:500]}
        for message in thumbnail_errors
    )
    result = {
        # A failed or skipped Wayback lookup leaves earliest_online_date unknown, so
        # "partial" lets --resume retry the record once Wayback is reachable.
        "status": "partial" if archive_errors else "ok",
        "retrieved_at": retrieved_at,
        "url": extraction["url"],
        "metadata": extraction["metadata"],
        "field_sources": extraction["field_sources"],
        "missing_fields": extraction["missing_fields"],
        "errors": errors,
    }
    if archive is not None:
        result["wayback"] = archive
    if thumbnail is not None:
        # Relative to the output directory, so the sidecar stays valid when the output moves.
        result["thumbnail"] = {"url": thumbnail_url, "path": thumbnail.relative_to(output).as_posix()}

    restore_true_metadata(record, extra)
    evidence_source = extraction["url"] or record["path"].as_posix()
    apply_metadata(extra, extraction, retrieved_at, evidence_source, original_url=original_url)
    if archive:
        apply_archive(extra, archive, retrieved_at)
    extra.setdefault("stage_results", {})["web"] = result


def run(records, output, *, workers=8, resume=False):
    from dotenv import load_dotenv

    load_dotenv()
    cookie_file = cookie_file_from_env()
    return run_records(
        "web",
        records,
        output,
        each_record(lambda record, extra: enrich_record(record, extra, cookie_file, output)),
        workers=workers,
        resume=resume,
    )
