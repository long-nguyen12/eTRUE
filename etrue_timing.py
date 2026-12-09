import argparse
import statistics
from pathlib import Path

from stages import PIPELINE_STAGES
from stages.runner import result_key
from stages.text_prompts import TEXT_PROMPT_JOBS
from utils.files import now, read_json, write_json
from utils.timing import EMISSIONS_FILE, RUNS_FILE, read_runs

PILLARS = ("provenance", "source", "date", "location", "motivation")
TEXT_JOBS = tuple(job["name"] for job in TEXT_PROMPT_JOBS)
EMISSION_KEYS = ("emissions_kg", "energy_kwh", "gpu_energy_kwh", "cpu_energy_kwh", "ram_energy_kwh")

# Pillars each component produces fields or evidence for. Edit here if the pipeline changes.
COMPONENT_PILLARS = {
    "build": PILLARS,  # sidecar skeletons and dataset metadata
    "bootstrap": PILLARS,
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
    by_stage = {}
    for run in runs:
        summary = by_stage.setdefault(
            run["stage"], {"runs": 0, "wall_seconds_all_runs": 0.0, "latest_ok_run": None}
        )
        summary["runs"] += 1
        summary["wall_seconds_all_runs"] = round(
            summary["wall_seconds_all_runs"] + (run.get("wall_seconds") or 0.0), 3
        )
        if any(isinstance(run.get(key), (int, float)) for key in EMISSION_KEYS):
            summary["tracked_runs"] = summary.get("tracked_runs", 0) + 1
            for key in EMISSION_KEYS:
                value = run.get(key)
                if isinstance(value, (int, float)):
                    total_key = key + "_all_runs"
                    summary[total_key] = round(summary.get(total_key, 0.0) + float(value), 9)
        if run.get("status") == "ok":
            summary["latest_ok_run"] = run
    return by_stage


def summarize_emissions(runs):
    tracked = [run for run in runs if any(isinstance(run.get(key), (int, float)) for key in EMISSION_KEYS)]
    if not tracked:
        return None
    totals = {
        key: round(sum(float(run[key]) for run in tracked if isinstance(run.get(key), (int, float))), 9)
        for key in EMISSION_KEYS
    }
    return {
        "tracked_runs": len(tracked),
        "total_runs": len(runs),
        **totals,
        "countries": sorted({run["country_iso_code"] for run in tracked if run.get("country_iso_code")}),
        "gpu_models": sorted({run["gpu_model"] for run in tracked if run.get("gpu_model")}),
    }


def attribute(component_seconds):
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
    raw_runs = read_runs(output)
    runs = summarize_runs(raw_runs)
    emissions = summarize_emissions(raw_runs)
    component_seconds = {component: sum(values) for component, values in component_times.items()}
    for component in RUN_ONLY:
        latest = (runs.get(component) or {}).get("latest_ok_run")
        component_seconds[component] = float(latest["wall_seconds"]) if latest else 0.0
    total = sum(component_seconds.values())
    report = {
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
    if emissions is not None:
        report["emissions"] = emissions
    return report


def _hours(seconds):
    if seconds < 60:
        return "%.1f s" % seconds
    if seconds < 3600:
        return "%.1f min" % (seconds / 60)
    return "%.2f h" % (seconds / 3600)


def _mean(value):
    return "-" if value is None else "%.2f" % value


def _energy(kwh):
    if kwh is None:
        return "-"
    if kwh < 0.01:
        return "%.2f Wh" % (kwh * 1000)
    return "%.3f kWh" % kwh


def _co2(kg):
    if kg is None:
        return "-"
    if kg < 1.0:
        return "%.2f g" % (kg * 1000)
    return "%.3f kg" % kg


def print_report(report):
    total = report["total_processing_seconds"] or 1.0
    emissions = report.get("emissions")
    print("Records: %d   total processing time: %s   wall-clock of all logged runs: %s" % (
        report["records"], _hours(report["total_processing_seconds"]), _hours(report["wall_seconds_all_runs"]),
    ))
    if emissions:
        print("Energy (all logged runs): %s (GPU %s, CPU %s, RAM %s)   CO2eq: %s" % (
            _energy(emissions["energy_kwh"]),
            _energy(emissions["gpu_energy_kwh"]),
            _energy(emissions["cpu_energy_kwh"]),
            _energy(emissions["ram_energy_kwh"]),
            _co2(emissions["emissions_kg"]),
        ))
    if emissions:
        print("\n%-26s %9s %11s %11s %13s %11s %10s" % (
            "stage / component", "records", "processing", "s/record", "latest wall", "energy", "CO2eq",
        ))
    else:
        print("\n%-26s %9s %11s %11s %13s" % ("stage / component", "records", "processing", "s/record", "latest wall"))
    for stage, values in report["stages"].items():
        latest = values.get("latest_ok_run") or {}
        row = "%-26s %9d %11s %11s %13s" % (
            stage, values["records_timed"], _hours(values["total_seconds"]), _mean(values["mean_seconds"]),
            _hours(latest["wall_seconds"]) if latest else "-",
        )
        if emissions:
            row += " %11s %10s" % (
                _energy(values.get("energy_kwh_all_runs")), _co2(values.get("emissions_kg_all_runs")),
            )
        print(row)
        if stage == "text":
            for job, job_values in report["text_jobs"].items():
                print("  %-24s %9d %11s %11s" % (
                    "text." + job, job_values["records_timed"], _hours(job_values["total_seconds"]),
                    _mean(job_values["mean_seconds"]),
                ))
    for step, values in report["whole_dataset_steps"].items():
        latest = values.get("latest_ok_run") or {}
        row = "%-26s %9s %11s %11s %13s" % (
            step, latest.get("records", "-"), _hours(latest["wall_seconds"]) if latest else "-", "-",
            _hours(latest["wall_seconds"]) if latest else "-",
        )
        if emissions:
            row += " %11s %10s" % (
                _energy(values.get("energy_kwh_all_runs")), _co2(values.get("emissions_kg_all_runs")),
            )
        print(row)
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
    emissions_path = args.output / EMISSIONS_FILE
    extra = f", emissions: {emissions_path}" if emissions_path.is_file() else ""
    print("\nReport: %s (run log: %s%s)" % (args.output / "timing_report.json", args.output / RUNS_FILE, extra))


if __name__ == "__main__":
    main()
