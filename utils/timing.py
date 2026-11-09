"""Wall-clock log of dataset-construction runs: one JSON line per build or stage invocation.

Per-record processing time lives in each sidecar (stage_results[...]["elapsed_seconds"]);
this log adds the wall-clock time of every run, including whole-dataset steps such as
build, audit and export. etrue_timing.py combines both into a report.
"""

import json
import sys
from pathlib import Path

RUNS_FILE = "timing_runs.jsonl"


def device_name():
    """GPU name when a stage loaded torch with CUDA, otherwise None."""
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return None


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
