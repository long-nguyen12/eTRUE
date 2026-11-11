#!/usr/bin/env bash
# Rebuild eTRUE from scratch on the GPU server, on the records kept by check_internet_records.py.
#
#   bash rebuild_etrue.sh [OUTPUT]            fresh run (OUTPUT must not exist; default data/eTRUE_kept)
#   bash rebuild_etrue.sh OUTPUT --resume     continue an interrupted run in OUTPUT
#
# Preflight checks stop the run before any work when the GPU, a library, the Serper key or
# Wayback is unavailable: the previous run lost every search and most Wayback results that way.
# The network cache lives in OUTPUT/cache, so a fresh OUTPUT also means a fresh (cold) cache.
# Run it inside tmux or nohup: the full enrichment took about 20 hours on an RTX A6000.
set -euo pipefail

OUTPUT="${1:-data/eTRUE_kept}"
MODE="${2:-}"
SOURCE="data/TRUE_Dataset"
IDS="data/eTRUE_filtered/kept_ids.txt"
LOG="${OUTPUT%/}_rebuild.log"

if [ "$MODE" != "--resume" ] && [ -e "$OUTPUT" ]; then
    echo "$OUTPUT already exists: choose a new directory, or pass --resume to continue it." >&2
    exit 1
fi
if [ "$MODE" = "--resume" ] && [ ! -d "$OUTPUT/annotations" ]; then
    echo "$OUTPUT has no annotations to resume." >&2
    exit 1
fi
exec > >(tee -a "$LOG") 2>&1
echo "== $(date -u +%FT%TZ) rebuild into $OUTPUT ${MODE} (log: $LOG)"

echo "== preflight"
python - "$SOURCE" "$IDS" <<'PY'
import shutil
import sys
from pathlib import Path

source, ids = Path(sys.argv[1]), Path(sys.argv[2])
problems = []

for module in ("torch", "transformers", "yt_dlp", "bs4", "PIL", "numpy", "requests", "dotenv"):
    try:
        __import__(module)
    except ImportError as error:
        problems.append(f"missing library {module}: {error} (pip install -r requirements.txt)")

try:
    import torch
    if not torch.cuda.is_available():
        problems.append("CUDA is not available")
    else:
        print("GPU:", torch.cuda.get_device_name(0), "| bf16:", torch.cuda.is_bf16_supported())
except ImportError:
    pass

for path in (source / "train_val", source / "test", source / "train_val_output", source / "test_output", ids):
    if not path.exists():
        problems.append(f"missing {path}")

from dotenv import load_dotenv
import os
import requests

load_dotenv(".env")  # explicit path: find_dotenv() cannot locate it from a stdin script
try:
    from stages.search_clients import text_search

    provider, search = text_search()
    if provider != "Serper":
        print(f"WARNING: text search uses {provider}; set SERPER_API_KEY to use Serper")
    hits = search(requests.Session(), "flooding Hanoi Typhoon Yagi")
    if not hits:
        problems.append(f"{provider} returned no results for a test query")
    else:
        print(f"{provider}: OK ({len(hits)} results, e.g. {hits[0]['url']})")
except Exception as error:
    problems.append(f"text search: {type(error).__name__}: {error}")

try:
    response = requests.get(
        "https://web.archive.org/cdx/search/cdx",
        params={"url": "example.com", "limit": 1, "output": "json"},
        timeout=20,
    )
    response.raise_for_status()
    print("Wayback: OK")
except Exception as error:
    problems.append(f"Wayback is unreachable ({type(error).__name__}: {error}); "
                    "without it earliest_online_date stays empty")

if not os.environ.get("GOOGLE_CLOUD_VISION_API_KEY"):
    print("WARNING: GOOGLE_CLOUD_VISION_API_KEY is not set; reverse-image search will be skipped")
if not shutil.which("deno"):
    print("WARNING: deno is not installed; yt-dlp extracts YouTube without a JS runtime (some formats missing)")

if problems:
    print("PREFLIGHT FAILED:")
    for problem in problems:
        print("  -", problem)
    sys.exit(1)
print("preflight OK")
PY

if [ "$MODE" = "--resume" ]; then
    echo "== enrich (resume)"
    python etrue_enrich.py all --source "$SOURCE" --output "$OUTPUT" --resume
else
    echo "== build: kept records only"
    python etrue_build.py --source "$SOURCE" --output "$OUTPUT" --ids "$IDS"
    echo "== enrich: all stages, fresh cache in $OUTPUT/cache"
    python etrue_enrich.py all --source "$SOURCE" --output "$OUTPUT"
fi

echo "== timing report"
python etrue_timing.py --output "$OUTPUT"

echo "== records that may need a rerun (error/partial/parse_error per stage)"
python - "$OUTPUT" <<'PY'
import collections
import json
import sys
from pathlib import Path

counts = collections.defaultdict(collections.Counter)
for path in Path(sys.argv[1], "annotations").glob("*.json"):
    for stage, result in (json.loads(path.read_text(encoding="utf-8")).get("stage_results") or {}).items():
        if isinstance(result, dict) and result.get("status") in {"error", "partial", "parse_error"}:
            counts[stage][result["status"]] += 1
for stage, statuses in sorted(counts.items()):
    print(f"  {stage}: {dict(statuses)}")
print("Rerun incomplete records with: bash rebuild_etrue.sh", sys.argv[1], "--resume")
PY
echo "== $(date -u +%FT%TZ) done"
