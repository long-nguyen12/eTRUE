"""Keep TRUE records whose online video yields usable uploader and caption metadata."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from utils.cache import configure_cache
from utils.files import now, read_json, write_json
from utils.json_ld import public_http_url
from utils.media_metadata import (
    CORE_METADATA_FIELDS,
    extract_html,
    extract_media,
    has_usable_metadata,
)
from utils.records import canonical_video_key, load_records, normalize_platform
from utils.social_url import normalize_social_url
from utils.ytdlp import cookie_file_from_env

REASON_LABELS = {
    "missing_url": "Missing video URL",
    "invalid_url": "Invalid URL",
    "no_video_format": "No video stream exposed by yt-dlp",
    "missing_metadata": "No usable metadata extracted",
    "insufficient_metadata": "Missing uploader identity or meaningful title/description",
    "yt_dlp_metadata_found": "Metadata extracted by yt-dlp",
    "html_metadata_found": "Metadata extracted from HTML",
    "probe_failed": "yt-dlp could not read the URL",
    "all_equivalent_urls_failed": "All equivalent URLs failed",
    "probe_inconclusive": "Video availability is inconclusive",
    "all_equivalent_urls_inconclusive": "All equivalent URLs are inconclusive",
    "html_extraction_failed": "HTML fallback could not extract metadata",
    "transient_error": "Temporary network or rate-limit error; rerun to retry",
}


def probe_video(url, session=None, cookie_file=None):
    import requests

    owns_session = session is None
    session = session or requests.Session()
    try:
        extraction = extract_media(url, session, cookie_file)
    finally:
        if owns_session:
            session.close()
    return probe_result(extraction)


def probe_result(extraction):
    return {
        **extraction["video"],
        "has_video": extraction["has_video"],
        "metadata_status": extraction["metadata_status"],
        "metadata": extraction["metadata"],
        "metadata_field_sources": extraction["field_sources"],
        "missing_metadata_fields": extraction["missing_fields"],
        "metadata_errors": extraction["errors"],
    }


def _metadata_count(result):
    metadata = result.get("metadata") or {}
    return sum(bool(metadata.get(field)) for field in CORE_METADATA_FIELDS)


def check_group(records, session=None, cookie_file=None, checks_by_url=None):
    urls = list(
        dict.fromkeys(
            str(
                record.get(
                    "video_url",
                    (record["data"].get("video_information") or {}).get("video_url"),
                )
                or ""
            ).strip()
            for record in records
        )
    )
    checks = []
    for url in urls:
        result = (
            checks_by_url[url]
            if checks_by_url is not None
            else probe_video(url, session, cookie_file)
        )
        if result["decision"] == "keep" and not has_usable_metadata(
            result.get("metadata"), url
        ):
            result = {
                **result,
                "decision": "discard",
                "reason": "insufficient_metadata",
                "error": None,
            }
        checks.append({"url": url or None, **result})
        if result["decision"] == "keep" and result["metadata_status"] == "complete":
            break

    kept_checks = [check for check in checks if check["decision"] == "keep"]
    best = max(kept_checks or checks, key=_metadata_count)
    kept = best if kept_checks else None
    if kept:
        decision = "keep"
        reason = kept["reason"]
        successful_url = kept["url"]
    elif any(check["decision"] == "unknown" for check in checks):
        decision = "unknown"
        reason = (
            checks[0]["reason"]
            if len(checks) == 1
            else "all_equivalent_urls_inconclusive"
        )
        successful_url = None
    else:
        decision = "discard"
        reason = (
            checks[0]["reason"] if len(checks) == 1 else "all_equivalent_urls_failed"
        )
        successful_url = None

    return {
        "decision": decision,
        "reason": reason,
        "successful_url": successful_url,
        "metadata_status": best["metadata_status"],
        "metadata": best["metadata"],
        "metadata_field_sources": best["metadata_field_sources"],
        "missing_metadata_fields": best["missing_metadata_fields"],
        "metadata_url": best["url"],
        "checks": checks,
    }


def breakdown(rows, field):
    values = defaultdict(Counter)
    for row in rows:
        values[row[field]]["total"] += 1
        values[row[field]][row["decision"]] += 1
    return {
        name: {
            "total": counts["total"],
            "kept": counts["keep"],
            "discarded": counts["discard"],
            "unknown": counts["unknown"],
        }
        for name, counts in sorted(values.items())
    }


def metadata_breakdown(rows, field):
    values = defaultdict(Counter)
    for row in rows:
        counts = values[row[field]]
        counts["total"] += 1
        counts[row["metadata_status"]] += 1
        for metadata_field in CORE_METADATA_FIELDS:
            if (row.get("metadata") or {}).get(metadata_field):
                counts[metadata_field] += 1
    return {
        name: {
            "total": counts["total"],
            "complete": counts["complete"],
            "partial": counts["partial"],
            "missing": counts["missing"],
            "field_coverage": {
                metadata_field: counts[metadata_field]
                for metadata_field in CORE_METADATA_FIELDS
            },
        }
        for name, counts in sorted(values.items())
    }


def analyze(source, session=None, cookie_file=None):
    import requests

    records = load_records(source)
    print(f"Input: {len(records)} records", flush=True)
    groups = defaultdict(list)
    for record in records:
        video = record["data"].get("video_information") or {}
        try:
            url = normalize_social_url(video.get("video_url"), resolve_redirects=False)[
                "url"
            ]
            key = (
                canonical_video_key(url, record["claim_id"])
                if public_http_url(url)
                else "claim:" + record["claim_id"]
            )
        except ValueError:
            url = str(video.get("video_url") or "").strip()
            key = "claim:" + record["claim_id"]
        record["video_url"] = url
        record["canonical_key"] = key
        groups[key].append(record)

    owns_session = session is None
    session = session or requests.Session()
    session.headers["User-Agent"] = "eTRUE-research-dataset/1.0"
    cookie_file = cookie_file if cookie_file is not None else cookie_file_from_env()
    group_results = {}
    urls = list(dict.fromkeys(record["video_url"] for record in records))
    valid_urls = [url for url in urls if public_http_url(url)]

    def records_where(predicate):
        """Count records whose group has at least one URL matching ``predicate``."""
        return sum(
            len(group)
            for group in groups.values()
            if any(predicate(record["video_url"]) for record in group)
        )

    def kept(url):
        return extractions[url]["video"]["decision"] == "keep"

    stage_counts = {"input": len(records), "url_exists": records_where(public_http_url)}
    try:
        print(f"After URL check: {stage_counts['url_exists']} records remaining", flush=True)
        extractions = {
            url: extract_media(url, session, cookie_file, html_fallback=False)
            for url in urls
            if not public_http_url(url)
        }
        for number, url in enumerate(valid_urls, 1):
            print(f"yt-dlp {number}/{len(valid_urls)}: {url}", flush=True)
            extractions[url] = extract_media(
                url, session, cookie_file, html_fallback=False
            )

        stage_counts["yt_dlp_success"] = records_where(
            lambda url: extractions[url]["yt_dlp_success"]
        )
        stage_counts["video_exists"] = records_where(
            lambda url: extractions[url]["has_video"]
        )
        stage_counts["yt_dlp_kept"] = records_where(kept)
        stage_counts["html_fallback"] = (
            stage_counts["url_exists"] - stage_counts["yt_dlp_kept"]
        )
        print(
            f"After yt-dlp extraction: {stage_counts['yt_dlp_success']} records extracted, "
            f"{stage_counts['video_exists']} with a video stream, "
            f"{stage_counts['yt_dlp_kept']} with usable metadata; "
            f"{stage_counts['html_fallback']} need HTML fallback",
            flush=True,
        )

        fallback_urls = [url for url in valid_urls if not kept(url)]
        for number, url in enumerate(fallback_urls, 1):
            print(f"HTML fallback {number}/{len(fallback_urls)}: {url}", flush=True)
            extract_html(extractions[url], session)
        stage_counts["html_kept"] = records_where(kept) - stage_counts["yt_dlp_kept"]
        print(
            f"After HTML fallback: {stage_counts['html_kept']} more records with usable metadata",
            flush=True,
        )
        checks_by_url = {url: probe_result(value) for url, value in extractions.items()}

        for key, group in sorted(groups.items()):
            claim_ids = sorted(record["claim_id"] for record in group)
            result = check_group(group, session, cookie_file, checks_by_url)
            group_results[key] = {"claim_ids": claim_ids, **result}
            for check in result["checks"]:
                if check["error"]:
                    print(
                        f"  {', '.join(claim_ids)} ({check['url'] or 'missing URL'}): "
                        f"{check['error']}",
                        flush=True,
                    )
    finally:
        if owns_session:
            session.close()

    rows = []
    for record in records:
        video = record["data"].get("video_information") or {}
        key = record["canonical_key"]
        result = group_results[key]
        rows.append(
            {
                "claim_id": record["claim_id"],
                "split": record["split"],
                "platform": normalize_platform(video.get("platform")),
                "video_url": record["video_url"] or None,
                "decision": result["decision"],
                "reason": result["reason"],
                "metadata_status": result["metadata_status"],
                "metadata": {
                    field: result["metadata"][field]
                    for field in CORE_METADATA_FIELDS + ("webpage_url",)
                    if field in result["metadata"]
                },
                "metadata_field_sources": result["metadata_field_sources"],
                "errors": [
                    {"url": check["url"], **error}
                    for check in result["checks"]
                    for error in check["metadata_errors"]
                ],
            }
        )
    rows.sort(key=lambda row: row["claim_id"])

    kept_ids = [row["claim_id"] for row in rows if row["decision"] == "keep"]
    discarded_ids = [row["claim_id"] for row in rows if row["decision"] == "discard"]
    unknown_ids = [row["claim_id"] for row in rows if row["decision"] == "unknown"]
    stage_counts["metadata"] = len(kept_ids)
    print(
        f"After metadata check: {len(kept_ids)} kept, {len(discarded_ids)} discarded, "
        f"{len(unknown_ids)} inconclusive (rerun to retry)",
        flush=True,
    )
    all_ids = {record["claim_id"] for record in records}
    assert len(rows) == len(kept_ids) + len(discarded_ids) + len(unknown_ids)
    assert set(kept_ids).isdisjoint(discarded_ids)
    assert set(kept_ids).isdisjoint(unknown_ids)
    assert set(discarded_ids).isdisjoint(unknown_ids)
    assert set(kept_ids).union(discarded_ids, unknown_ids) == all_ids

    total = len(rows)
    status_counts = Counter(row["metadata_status"] for row in rows)
    summary = {
        "total_records": total,
        "kept_records": len(kept_ids),
        "discarded_records": len(discarded_ids),
        "unknown_records": len(unknown_ids),
        "kept_percentage": round(100 * len(kept_ids) / total, 2) if total else 0,
        "discarded_percentage": (
            round(100 * len(discarded_ids) / total, 2) if total else 0
        ),
        "unknown_percentage": round(100 * len(unknown_ids) / total, 2) if total else 0,
    }
    metadata_summary = {
        "complete": status_counts["complete"],
        "partial": status_counts["partial"],
        "missing": status_counts["missing"],
        "field_coverage": {
            field: sum(bool((row.get("metadata") or {}).get(field)) for row in rows)
            for field in CORE_METADATA_FIELDS
        },
    }
    return (
        {
            "generated_at": now(),
            "summary": summary,
            "stage_counts": stage_counts,
            "metadata_summary": metadata_summary,
            "discard_reasons": dict(
                sorted(
                    Counter(
                        row["reason"] for row in rows if row["decision"] == "discard"
                    ).items()
                )
            ),
            "unknown_reasons": dict(
                sorted(
                    Counter(
                        row["reason"] for row in rows if row["decision"] == "unknown"
                    ).items()
                )
            ),
            "by_platform": breakdown(rows, "platform"),
            "by_split": breakdown(rows, "split"),
            "metadata_by_platform": metadata_breakdown(rows, "platform"),
            "records": rows,
        },
        kept_ids,
        discarded_ids,
        unknown_ids,
    )


def markdown_cell(value):
    return str(value or "").replace("\n", " ").replace("|", "\\|")


def render_report(result):
    summary = result["summary"]
    metadata = result["metadata_summary"]
    lines = [
        "# TRUE discard pipeline report",
        "",
        f"- Total records: **{summary['total_records']}**",
        f"- Kept (metadata extracted): **{summary['kept_records']}** ({summary['kept_percentage']:.2f}%)",
        f"- Discarded: **{summary['discarded_records']}** ({summary['discarded_percentage']:.2f}%)",
        f"- Video inconclusive: **{summary['unknown_records']}** ({summary['unknown_percentage']:.2f}%)",
        f"- Metadata complete: **{metadata['complete']}**",
        f"- Metadata partial: **{metadata['partial']}**",
        f"- Metadata missing: **{metadata['missing']}**",
        "",
        "Kept records require an uploader name or profile and a meaningful title or description. "
        "Filenames, video IDs, placeholder text, and a date alone do not qualify.",
        "",
        "## Metadata field coverage",
        "",
        "| Field | Records |",
        "| --- | ---: |",
    ]
    for field, count in metadata["field_coverage"].items():
        lines.append(f"| {markdown_cell(field)} | {count} |")

    for title, reasons in (
        ("Discard reasons", result["discard_reasons"]),
        ("Inconclusive reasons", result["unknown_reasons"]),
    ):
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                "| Reason | Records |",
                "| --- | ---: |",
            ]
        )
        if reasons:
            for reason, count in reasons.items():
                lines.append(
                    f"| {REASON_LABELS.get(reason, reason)} (`{reason}`) | {count} |"
                )
        else:
            lines.append("| None | 0 |")

    lines.extend(
        [
            "",
            "## Metadata coverage by platform",
            "",
            "| Platform | Total | Complete | Partial | Missing | Title | Description | Uploader | Profile | Date |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for platform, counts in result["metadata_by_platform"].items():
        fields = counts["field_coverage"]
        lines.append(
            f"| {markdown_cell(platform)} | {counts['total']} | {counts['complete']} | "
            f"{counts['partial']} | {counts['missing']} | {fields['title']} | "
            f"{fields['description']} | {fields['uploader_name']} | "
            f"{fields['uploader_profile']} | {fields['upload_date']} |"
        )

    for title, values in (
        ("Platform", result["by_platform"]),
        ("Split", result["by_split"]),
    ):
        lines.extend(
            [
                "",
                f"## Filter decision by {title.lower()}",
                "",
                f"| {title} | Total | Kept | Discarded | Inconclusive |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for name, counts in values.items():
            lines.append(
                f"| {markdown_cell(name)} | {counts['total']} | {counts['kept']} | "
                f"{counts['discarded']} | {counts['unknown']} |"
            )

    for decision, title in (
        ("discard", "Discarded records"),
        ("unknown", "Inconclusive records"),
    ):
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                "| Claim ID | Split | Platform | URL | Reason | Metadata | Errors |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for row in result["records"]:
            if row["decision"] == decision:
                errors = "; ".join(
                    f"{error['provider']}: {error['message'][:160]}"
                    for error in row.get("errors") or []
                )
                lines.append(
                    f"| {markdown_cell(row['claim_id'])} | {markdown_cell(row['split'])} | "
                    f"{markdown_cell(row['platform'])} | {markdown_cell(row['video_url'])} | "
                    f"{REASON_LABELS.get(row['reason'], row['reason'])} | {row['metadata_status']} | "
                    f"{markdown_cell(errors)} |"
                )
    return "\n".join(lines) + "\n"


def write_outputs(output, result, kept_ids, discarded_ids, unknown_ids, source=None):
    output.mkdir(parents=True, exist_ok=True)
    result.setdefault("stage_counts", {})["store"] = len(kept_ids)
    write_json(output / "internet_extraction.json", result)
    if source is not None:
        kept_records = [
            {
                **read_json(source / row["split"] / (row["claim_id"] + ".json")),
                "claim_id": row["claim_id"],
                "split": row["split"],
                "extracted_metadata": row["metadata"],
            }
            for row in result["records"]
            if row["decision"] == "keep"
        ]
        write_json(output / "kept_records.json", kept_records)
    (output / "kept_ids.txt").write_text(
        "\n".join(kept_ids) + ("\n" if kept_ids else ""), encoding="utf-8"
    )
    (output / "discarded_ids.txt").write_text(
        "\n".join(discarded_ids) + ("\n" if discarded_ids else ""), encoding="utf-8"
    )
    (output / "unknown_ids.txt").write_text(
        "\n".join(unknown_ids) + ("\n" if unknown_ids else ""), encoding="utf-8"
    )
    (output / "internet_extraction_report.md").write_text(
        render_report(result), encoding="utf-8"
    )
    print(
        f"After store: {len(kept_ids)} records remaining (saved to {output})",
        flush=True,
    )


def main():
    from dotenv import load_dotenv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/TRUE_Dataset"))
    parser.add_argument("--output", type=Path, default=Path("data/eTRUE_filtered"))
    parser.add_argument(
        "--cache",
        type=Path,
        default=None,
        help="Network cache file; a rerun reuses finished checks and retries only "
        "transient failures (default: OUTPUT/cache/network.sqlite)",
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="Always call network services"
    )
    args = parser.parse_args()
    load_dotenv()

    configure_cache(
        None if args.no_cache else args.cache or args.output / "cache" / "network.sqlite"
    )
    try:
        result, kept_ids, discarded_ids, unknown_ids = analyze(args.source)
        write_outputs(
            args.output, result, kept_ids, discarded_ids, unknown_ids, args.source
        )
    finally:
        configure_cache(None)
    summary = result["summary"]
    metadata = result["metadata_summary"]
    print(f"Checked: {summary['total_records']} records")
    print(f"Kept: {summary['kept_records']} ({summary['kept_percentage']:.2f}%)")
    print(
        f"Discarded: {summary['discarded_records']} ({summary['discarded_percentage']:.2f}%)"
    )
    print(
        f"Video inconclusive: {summary['unknown_records']} ({summary['unknown_percentage']:.2f}%)"
    )
    print(
        "Metadata: "
        f"{metadata['complete']} complete, {metadata['partial']} partial, "
        f"{metadata['missing']} missing"
    )


if __name__ == "__main__":
    main()
