from pillars.source import get_platform_source
from utils.evidence import add_evidence, add_field_evidence, remove_evidence_type
from stages.runner import each_record, run_records
from utils.files import trim
from utils.records import normalize_date


def import_existing_evidence(extra, data):
    evidences = data.get("evidences") or {}
    count = int(evidences.get("num_of_evidence") or 0)
    for number in range(1, count + 1):
        item = evidences.get("evidence" + str(number))
        if not isinstance(item, list) or not item:
            continue
        text = trim(item[0], 2000)
        references = item[1] if len(item) > 1 and isinstance(item[1], list) else []
        add_evidence(
            extra,
            "fact_check_evidence",
            references[0] if references else data.get("url"),
            text,
            references=references,
        )


def bootstrap_record(record, extra, source, force=False):
    data = record["data"]
    video = data.get("video_information") or {}
    extra["rating"] = data.get("rating")

    claim_evidence = add_evidence(
        extra,
        "claim_text",
        record["path"].relative_to(source).as_posix(),
        data.get("claim"),
        fields=("motivation.claimed_framing",),
    )
    metadata_evidence = add_evidence(
        extra,
        "dataset_video_metadata",
        record["path"].relative_to(source).as_posix(),
        "Video URL, platform, upload date, title, and description imported from TRUE.",
        fields=(
            "date.video_upload_date",
            "provenance.earliest_known_url",
            "provenance.earliest_known_date",
            "motivation.original_caption",
            "motivation.original_description",
        ),
    )
    # The same 5000 characters the text stage reads (text_grounding.text_input), so that a date
    # the text stage takes from the article is in the evidence it links to.
    article_evidence = add_evidence(
        extra,
        "fact_check_article",
        data.get("url"),
        trim(data.get("content"), 5000),
    )
    import_existing_evidence(extra, data)

    transcript = video.get("video_transcript")
    has_transcript = bool(str(transcript or "").strip())
    normalized = extra["normalized_video_information"]
    normalized["video_transcript"] = transcript if has_transcript else None
    normalized["transcript_status"] = "available" if has_transcript else "missing"
    normalized.pop("generated_transcript", None)
    extra.get("stage_results", {}).pop("asr", None)
    remove_evidence_type(extra, "asr_transcript")
    if has_transcript:
        add_evidence(
            extra,
            "dataset_transcript",
            record["path"].relative_to(source).as_posix(),
            trim(transcript, 2000),
        )

    if force or extra["motivation"]["claimed_framing"] is None:
        extra["motivation"]["claimed_framing"] = data.get("claim")
    upload_date = normalize_date(video.get("video_date"))
    if force or extra["date"]["video_upload_date"] is None:
        extra["date"]["video_upload_date"] = upload_date
    if force or extra["provenance"]["earliest_known_url"] is None:
        extra["provenance"]["earliest_known_url"] = video.get("video_url")
        extra["provenance"]["earliest_known_date"] = upload_date
        extra["provenance"]["provenance_status"] = "unknown"
        add_field_evidence(
            extra,
            "provenance.provenance_status",
            [metadata_evidence],
        )
    if force or extra["motivation"]["original_caption"] is None:
        extra["motivation"]["original_caption"] = video.get("video_headline")
    if force or extra["motivation"]["original_description"] is None:
        extra["motivation"]["original_description"] = video.get("video_description")

    platform = extra["normalized_video_information"].get("platform")
    official_source = get_platform_source(platform)
    if official_source:
        extra["source"]["uploader_name"] = official_source["name"]
        extra["source"]["original_source_name"] = official_source["name"]
        extra["source"]["source_type"] = official_source["source_type"]
        extra["source"]["source_is_uploader"] = True
        for field in (
            "source.uploader_name",
            "source.original_source_name",
            "source.source_type",
            "source.source_is_uploader",
        ):
            add_field_evidence(extra, field, [metadata_evidence])

    extra.setdefault("stage_results", {})["bootstrap"] = {
        "claim_evidence": claim_evidence,
        "metadata_evidence": metadata_evidence,
        "article_evidence": article_evidence,
    }


def run(records, source, output, force=False, *, resume=False):
    return run_records(
        "bootstrap",
        records,
        output,
        each_record(lambda record, extra: bootstrap_record(record, extra, source, force)),
        resume=resume,
    )
