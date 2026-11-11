"""Rebuild eTRUE from scratch on the GPU server, on the records kept by check_internet_records.py.

    python rebuild_etrue.py                                  fresh run into data/eTRUE_kept
    python rebuild_etrue.py --output data/eTRUE_kept --resume   continue an interrupted run

Preflight checks stop the run before any work when the GPU, a library, the search API key or
Wayback is unavailable: the previous run lost every search and most Wayback results that way.
The network cache lives in OUTPUT/cache, so a fresh OUTPUT also means a fresh (cold) cache.
Run it inside tmux or nohup: the full enrichment took about 20 hours on an RTX A6000.

When the Serper key runs out of credits the run stops instead of failing every remaining
record; put a new SERPER_API_KEY in .env and continue with --resume. Search results are
cached in OUTPUT/cache, so queries answered before the stop do not use credits again.
"""

import argparse
import collections
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parent
SOURCE = Path("data/TRUE_Dataset")
IDS = Path("data/eTRUE_filtered/kept_ids.txt")
INCOMPLETE = {"error", "partial", "parse_error"}


class Tee:
    """Send everything printed to the console and to the log file."""

    def __init__(self, console, log):
        self.console, self.log = console, log

    def write(self, text):
        self.console.write(text)
        self.log.write(text)

    def flush(self):
        self.console.flush()
        self.log.flush()


def run(*arguments):
    """Run a repository script with this interpreter, streaming its output; stop on failure."""
    command = [sys.executable, *map(str, arguments)]
    print("$ " + " ".join(command), flush=True)
    environment = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    quota_exceeded = False
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        encoding="utf-8", errors="replace", env=environment,
    ) as process:
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            quota_exceeded = quota_exceeded or "SearchQuotaExceeded" in line
    if process.returncode:
        message = f"{arguments[0]} failed with exit code {process.returncode}"
        if quota_exceeded:
            message += (
                "\nThe search API key ran out of credits (or was rejected). Unfinished records were left"
                " untouched: put a new SERPER_API_KEY in .env, then run\n"
                "    python rebuild_etrue.py --output <same output> --resume"
            )
        raise SystemExit(message)


def preflight():
    """Problems that would spoil the run; warnings are printed but do not stop it."""
    problems = []
    for module in ("torch", "transformers", "yt_dlp", "bs4", "PIL", "numpy", "requests", "dotenv"):
        try:
            __import__(module)
        except ImportError as error:
            problems.append(f"missing library {module}: {error} (pip install -r requirements.txt)")

    try:
        import torch

        if torch.cuda.is_available():
            print("GPU:", torch.cuda.get_device_name(0), "| bf16:", torch.cuda.is_bf16_supported())
        else:
            problems.append("CUDA is not available")
    except ImportError:
        pass

    for path in (SOURCE / "train_val", SOURCE / "test", SOURCE / "train_val_output", SOURCE / "test_output", IDS):
        if not path.exists():
            problems.append(f"missing {path}")

    import requests
    from dotenv import load_dotenv

    load_dotenv(".env")
    try:
        from stages.search_clients import text_search

        provider, search = text_search()
        if provider != "Serper":
            print(f"WARNING: text search uses {provider}; set SERPER_API_KEY to use Serper")
        hits = search(requests.Session(), "flooding Hanoi Typhoon Yagi")
        if hits:
            print(f"{provider}: OK ({len(hits)} results, e.g. {hits[0]['url']})")
        else:
            problems.append(f"{provider} returned no results for a test query")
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
        problems.append(
            f"Wayback is unreachable ({type(error).__name__}: {error}); "
            "without it earliest_online_date stays empty"
        )

    if not os.environ.get("GOOGLE_CLOUD_VISION_API_KEY"):
        print("WARNING: GOOGLE_CLOUD_VISION_API_KEY is not set; reverse-image search will be skipped")
    if not shutil.which("deno"):
        print("WARNING: deno is not installed; yt-dlp extracts YouTube without a JS runtime (some formats missing)")
    return problems


def incomplete_records(output):
    """{stage: {status: count}} for stage results that a --resume run would retry."""
    counts = collections.defaultdict(collections.Counter)
    for path in (Path(output) / "annotations").glob("*.json"):
        results = json.loads(path.read_text(encoding="utf-8")).get("stage_results") or {}
        for stage, result in results.items():
            if isinstance(result, dict) and result.get("status") in INCOMPLETE:
                counts[stage][result["status"]] += 1
    return {stage: dict(statuses) for stage, statuses in sorted(counts.items())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("data/eTRUE_kept"))
    parser.add_argument("--resume", action="store_true", help="Continue an interrupted run in --output")
    args = parser.parse_args(argv)

    os.chdir(REPOSITORY)  # the data paths and scripts are relative to the repository
    output = args.output
    if not args.resume and output.exists():
        raise SystemExit(f"{output} already exists: choose a new --output, or pass --resume to continue it.")
    if args.resume and not (output / "annotations").is_dir():
        raise SystemExit(f"{output} has no annotations to resume.")

    log_path = output.parent / (output.name + "_rebuild.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        console = sys.stdout
        sys.stdout = Tee(console, log)
        try:
            started = datetime.now(timezone.utc).isoformat(timespec="seconds")
            print(f"== {started} rebuild into {output}{' (resume)' if args.resume else ''}; log: {log_path}")

            print("== preflight")
            problems = preflight()
            if problems:
                print("PREFLIGHT FAILED:")
                for problem in problems:
                    print("  -", problem)
                raise SystemExit(1)
            print("preflight OK")

            if args.resume:
                print("== enrich (resume)")
                run("etrue_enrich.py", "all", "--source", SOURCE, "--output", output, "--resume")
            else:
                print("== build: kept records only")
                run("etrue_build.py", "--source", SOURCE, "--output", output, "--ids", IDS)
                print(f"== enrich: all stages, fresh cache in {output / 'cache'}")
                run("etrue_enrich.py", "all", "--source", SOURCE, "--output", output)

            print("== timing report")
            run("etrue_timing.py", "--output", output)

            print("== records that may need a rerun (error/partial/parse_error per stage)")
            for stage, statuses in incomplete_records(output).items():
                print(f"  {stage}: {statuses}")
            print(f"Rerun incomplete records with: python rebuild_etrue.py --output {output} --resume")
            print(f"== {datetime.now(timezone.utc).isoformat(timespec='seconds')} done")
        finally:
            sys.stdout = console


if __name__ == "__main__":
    main()
