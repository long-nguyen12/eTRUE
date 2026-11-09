"""Report eTRUE dataset-construction time per stage, per Qwen text job and per pillar.

Per-record processing time comes from the sidecars: the stage runner writes
stage_results[...]["elapsed_seconds"] and the text stage adds one per prompt job in
stage_results.text.parts. Whole-dataset steps (build, audit, export) and wall-clock
totals come from OUTPUT/timing_runs.jsonl, written by etrue_build.py and etrue_enrich.py.

Processing time is the sum of per-record times. GPU batches are split evenly over their
records and threaded stages (web, search) count each record's own time, so it is the
sequential-equivalent cost and survives --resume and partial reruns; the wall-clock time
of parallel stages is lower and is reported separately. Pillars share components
(COMPONENT_PILLARS, following the pillar_pipelines diagram): "inclusive" counts a shared
component fully for every pillar it serves, "split" divides it evenly between them, so
split times add up to the total.
"""

import argparse
import statistics
from pathlib import Path

from stages import PIPELINE_STAGES
from stages.runner import result_key
from stages.text_prompts import TEXT_PROMPT_JOBS
from utils.files import now, read_json, write_json
from utils.timing import RUNS_FILE, read_runs

PILLARS = ("provenance", "source", "date", "location", "motivation")
TEXT_JOBS = tuple(job["name"] for job in TEXT_PROMPT_JOBS)

# Pillars each component produces fields or evidence for. Edit here if the pipeline changes.
COMPONENT_PILLARS = {
    "build": PILLARS,  # sidecar skeletons and dataset metadata
    "bootstrap": PILLARS,
    "match": ("provenance",),  # CLIP local near-duplicates
    "vision": ("location",),  # visual location route
    "web": ("provenance", "source", "date", "motivation"),  # yt-dlp metadata, Wayback
    "transcript": ("provenance", "date", "location", "motivation"),  # ASR evidence
    "search": PILLARS,  # search and reverse-image candidates feed every pillar
    "text.provenance_source": ("provenance", "source"),
    "text.date_location": ("date", "location"),
    "text.motivation": ("motivation",),
    "text.other": PILLARS,  # grounding and the pillar rules applied to all fields
    "factcheck": PILLARS,
    "location": ("location",),  # multi-source NER
    "geocode": ("location",),
    "audit": PILLARS,
    "export": PILLARS,
}
RUN_ONLY = ("build", "audit", "export")
RECORD_STAGES = tuple(stage for stage in PIPELINE_STAGES if stage not in RUN_ONLY) + ("transcript",)


def _seconds(result):
    value = result.get("elapsed_seconds") if isinstance(result, dict) else None
    return float(value) if isinstance(value, (int, float)) else None


def collect(output, ids=None):
    """Per-record seconds for every stage and text job, read from the sidecars."""
    stage_times = {stage: [] for stage in RECORD_STAGES}
    component_times = {component: [] for component in COMPONENT_PILLARS if component not in RUN_ONLY}
    records = 0
    for path in sorted((Path(output) / "annotations").glob("*.json")):
        if ids is not None and path.stem not in ids:
            continue
        records += 1
        results = read_json(path).get("stage_results") or {}
        for stage in RECORD_STAGES:
            result = results.get(result_key(stage))
            seconds = _seconds(result)
            if seconds is None:
                continue
            stage_times[stage].append(seconds)
            if stage != "text":
                component_times[stage].append(seconds)
                continue
            jobs = 0.0
            for job in TEXT_JOBS:
                job_seconds = _seconds((result.get("parts") or {}).get(job))
                if job_seconds is not None:
                    component_times["text." + job].append(job_seconds)
                    jobs += job_seconds
            component_times["text.other"].append(max(0.0, seconds - jobs))
    return records, stage_times, component_times


def summarize(values):
    if not values:
        return {"records_timed": 0, "total_seconds": 0.0, "mean_seconds": None, "median_seconds": None}
    return {
        "records_timed": len(values),
        "total_seconds": round(sum(values), 3),
        "mean_seconds": round(statistics.fmean(values), 3),
        "median_seconds": round(statistics.median(values), 3),
    }


def summarize_runs(runs):
    """Wall-clock per stage from the run log; the latest successful run comes last."""
    by_stage = {}
    for run in runs:
        summary = by_stage.setdefault(
            run["stage"], {"runs": 0, "wall_seconds_all_runs": 0.0, "latest_ok_run": None}
        )
        summary["runs"] += 1
        summary["wall_seconds_all_runs"] = round(
            summary["wall_seconds_all_runs"] + (run.get("wall_seconds") or 0.0), 3
        )
        if run.get("status") == "ok":
            summary["latest_ok_run"] = run
    return by_stage


def attribute(component_seconds):
    """Pillar times: inclusive counts shared components fully, split divides them evenly."""
    pillars = {
        pillar: {"inclusive_seconds": 0.0, "split_seconds": 0.0, "components": []} for pillar in PILLARS
    }
    for component, seconds in component_seconds.items():
        served = COMPONENT_PILLARS[component]
        for pillar in served:
            pillars[pillar]["inclusive_seconds"] += seconds
            pillars[pillar]["split_seconds"] += seconds / len(served)
            pillars[pillar]["components"].append(component)
    for values in pillars.values():
        values["inclusive_seconds"] = round(values["inclusive_seconds"], 3)
        values["split_seconds"] = round(values["split_seconds"], 3)
    return pillars


def build_report(output, ids=None):
    records, stage_times, component_times = collect(output, ids)
    runs = summarize_runs(read_runs(output))
    component_seconds = {component: sum(values) for component, values in component_times.items()}
    for component in RUN_ONLY:
        latest = (runs.get(component) or {}).get("latest_ok_run")
        component_seconds[component] = float(latest["wall_seconds"]) if latest else 0.0
    total = sum(component_seconds.values())
    return {
        "generated_at": now(),
        "records": records,
        "total_processing_seconds": round(total, 3),
        "stages": {
            stage: {**summarize(stage_times[stage]), **runs.get(stage, {})} for stage in RECORD_STAGES
        },
        "whole_dataset_steps": {component: runs.get(component, {}) for component in RUN_ONLY},
        "text_jobs": {job: summarize(component_times["text." + job]) for job in TEXT_JOBS + ("other",)},
        "components": {
            component: {"seconds": round(seconds, 3), "pillars": list(COMPONENT_PILLARS[component])}
            for component, seconds in component_seconds.items()
        },
        "pillars": attribute(component_seconds),
        "wall_seconds_all_runs": round(sum(run["wall_seconds_all_runs"] for run in runs.values()), 3),
    }


def _hours(seconds):
    if seconds < 60:
        return "%.1f s" % seconds
    if seconds < 3600:
        return "%.1f min" % (seconds / 60)
    return "%.2f h" % (seconds / 3600)


def _mean(value):
    return "-" if value is None else "%.2f" % value


def print_report(report):
    total = report["total_processing_seconds"] or 1.0
    print("Records: %d   total processing time: %s   wall-clock of all logged runs: %s" % (
        report["records"], _hours(report["total_processing_seconds"]), _hours(report["wall_seconds_all_runs"]),
    ))
    print("\n%-26s %9s %11s %11s %13s" % ("stage / component", "records", "processing", "s/record", "latest wall"))
    for stage, values in report["stages"].items():
        latest = values.get("latest_ok_run") or {}
        print("%-26s %9d %11s %11s %13s" % (
            stage, values["records_timed"], _hours(values["total_seconds"]), _mean(values["mean_seconds"]),
            _hours(latest["wall_seconds"]) if latest else "-",
        ))
        if stage == "text":
            for job, job_values in report["text_jobs"].items():
                print("  %-24s %9d %11s %11s" % (
                    "text." + job, job_values["records_timed"], _hours(job_values["total_seconds"]),
                    _mean(job_values["mean_seconds"]),
                ))
    for step, values in report["whole_dataset_steps"].items():
        latest = values.get("latest_ok_run") or {}
        print("%-26s %9s %11s %11s %13s" % (
            step, latest.get("records", "-"), _hours(latest["wall_seconds"]) if latest else "-", "-",
            _hours(latest["wall_seconds"]) if latest else "-",
        ))
    print("\n%-12s %12s %12s %8s" % ("pillar", "inclusive", "split", "split %"))
    for pillar, values in report["pillars"].items():
        print("%-12s %12s %12s %7.1f%%" % (
            pillar, _hours(values["inclusive_seconds"]), _hours(values["split_seconds"]),
            100 * values["split_seconds"] / total,
        ))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("data/eTRUE"))
    parser.add_argument("--ids", type=Path, help="Only these claim IDs (one per line), e.g. kept_ids.txt")
    args = parser.parse_args(argv)
    ids = None
    if args.ids:
        ids = {line.strip() for line in args.ids.read_text(encoding="utf-8").splitlines() if line.strip()}
    report = build_report(args.output, ids)
    write_json(args.output / "timing_report.json", report)
    print_report(report)
    print("\nReport: %s (run log: %s)" % (args.output / "timing_report.json", args.output / RUNS_FILE))


if __name__ == "__main__":
    main()
