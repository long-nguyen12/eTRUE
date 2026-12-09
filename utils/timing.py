import json
import logging
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

RUNS_FILE = "timing_runs.jsonl"
EMISSIONS_FILE = "emissions.csv"

log = logging.getLogger("etrue")


def device_name():
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return None


def _round_metric(value, digits=9):
    return None if value is None else round(float(value), digits)


def _emissions_summary(tracker, emissions):
    data = getattr(tracker, "final_emissions_data", None)
    kg = getattr(data, "emissions", None) if data is not None else None
    if kg is None:
        kg = emissions
    summary = {
        "emissions_kg": _round_metric(kg),
        "energy_kwh": _round_metric(getattr(data, "energy_consumed", None)),
        "gpu_energy_kwh": _round_metric(getattr(data, "gpu_energy", None)),
        "cpu_energy_kwh": _round_metric(getattr(data, "cpu_energy", None)),
        "ram_energy_kwh": _round_metric(getattr(data, "ram_energy", None)),
        "country_iso_code": getattr(data, "country_iso_code", None) or None,
        "gpu_model": getattr(data, "gpu_model", None) or None,
    }
    gpu_count = getattr(data, "gpu_count", None)
    if gpu_count is not None:
        summary["gpu_count"] = int(gpu_count)
    return {key: value for key, value in summary.items() if value is not None}


@contextmanager
def track_emissions(output, stage):
    from codecarbon import EmissionsTracker

    output_dir = Path(output)
    output_dir.mkdir(parents=True, exist_ok=True)
    # tracking_mode="machine" captures the container's GPU (including co-located llama-server)
    # together with container CPU and RAM.
    tracker = EmissionsTracker(
        project_name=stage,
        output_dir=str(output_dir),
        output_file=EMISSIONS_FILE,
        tracking_mode="machine",
        allow_multiple_runs=True,
        log_level="warning",
    )
    summary = {}
    tracker.start()
    try:
        yield summary
    finally:
        try:
            emissions = tracker.stop()
        except Exception as error:
            log.warning("CodeCarbon stop failed for %s: %s: %s", stage, type(error).__name__, error)
        else:
            summary.update(_emissions_summary(tracker, emissions))


def check_emissions_tracker():
    with TemporaryDirectory(prefix="etrue-codecarbon-") as directory:
        with track_emissions(directory, "preflight") as summary:
            time.sleep(0.05)
    return summary


def log_run(output, stage, *, started_at, wall_seconds, status, **details):
    entry = {
        "stage": stage,
        "started_at": started_at,
        "wall_seconds": round(wall_seconds, 3),
        "status": status,
        "device": device_name(),
        **details,
    }
    path = Path(output) / RUNS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def read_runs(output):
    path = Path(output) / RUNS_FILE
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
