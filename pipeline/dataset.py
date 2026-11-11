"""Read-only adapter for TRUE_Dataset's test split, without fact-check labels."""

import json
import re
from pathlib import Path

from utils.json_ld import public_http_url
from utils.records import normalize_date, normalize_platform, read_ids

from .pipeline import validate_payload

FRAME_EXTENSIONS = {".jpeg", ".jpg", ".png"}
VIDEO_EXTENSIONS = {
    ".mp4",
    ".webm",
    ".mov",
    ".mkv",
    ".avi",
    ".m4v",
    ".flv",
    ".ts",
    ".mpeg",
    ".mpg",
}


def list_test_ids(dataset_root, limit=None, ids_file=None):
    """Test IDs in test_set.txt order; ``ids_file`` keeps only the listed IDs (e.g. kept_ids.txt)."""
    root = Path(dataset_root).resolve()
    file_set = root.parent / "test_set.txt"
    items = [
        line.strip()
        for line in file_set.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    print(f"Found {len(items)} test records in {file_set}", flush=True)
    if ids_file is not None:
        wanted = set(read_ids(ids_file))
        items = [claim_id for claim_id in items if claim_id in wanted]
        print(f"Keeping {len(items)} test records listed in {ids_file}", flush=True)
    return items if limit is None else items[:limit]


def load_record(dataset_root, claim_id):
    root = Path(dataset_root).resolve()
    with (root / (claim_id + ".json")).open(encoding="utf-8-sig") as handle:
        data = json.load(handle)
    video = data.get("video_information") or {}
    payload = {"claim": data.get("claim")}
    frame_dir = root.parent / "test_output" / claim_id
    frames = (
        sorted(
            (
                path
                for path in frame_dir.iterdir()
                if path.is_file()
                and path.suffix.lower() in FRAME_EXTENSIONS
                and path.stem.isdecimal()
            ),
            key=lambda path: (int(path.stem), path.name),
        )
        if frame_dir.is_dir()
        else []
    )
    if frames:
        payload["keyframes"] = [str(path.resolve()) for path in frames]
    else:
        # test_video/<ID>.mp4, then a video inside test_video/<ID>/; otherwise the
        # post URL (below) is downloaded instead.
        video_dir = root.parent / "test_video"
        candidates = [video_dir / (claim_id + ".mp4")]
        if (video_dir / claim_id).is_dir():
            candidates += sorted(
                path
                for path in (video_dir / claim_id).iterdir()
                if path.suffix.lower() in VIDEO_EXTENSIONS
            )
        video_path = next((path for path in candidates if path.is_file()), None)
        if video_path:
            payload["video_path"] = str(video_path.resolve())

    post_url = video.get("video_url")
    if post_url and public_http_url(post_url):
        payload["post_url"] = post_url

    metadata = {}
    for source_field, target_field in (
        ("video_headline", "title"),
        ("video_description", "description"),
        ("platform", "platform"),
    ):
        value = video.get(source_field)
        if value:
            metadata[target_field] = (
                normalize_platform(value) if target_field == "platform" else value
            )
    upload_date = normalize_date(video.get("video_date"))
    if upload_date:
        metadata["upload_date"] = upload_date
    if metadata:
        payload["metadata"] = metadata
    transcript = video.get("video_transcript")
    if transcript:
        payload["transcript"] = transcript
    return validate_payload(payload)
