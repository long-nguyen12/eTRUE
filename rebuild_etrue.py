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
    def __init__(self, console, log):
        self.console, self.log = console, log

    def write(self, text):
        self.console.write(text)
        self.log.write(text)

    def flush(self):
        self.console.flush()
        self.log.flush()


def run(*arguments):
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
                "\nA search API key ran out of credits (or was rejected). Unfinished records were left"
                " untouched: put a new key in .env (SERPER_API_KEY or GOOGLE_CLOUD_VISION_API_KEY, as"
                " the error above says; SERPER_API_KEY takes several keys separated by commas, used"
                " in turn), then run\n"
                "    python rebuild_etrue.py --output <same output> --resume"
            )
        raise SystemExit(message)


def preflight():
    problems = []
    for module in ("torch", "transformers", "yt_dlp", "bs4", "PIL", "numpy", "requests", "dotenv", "codecarbon", "tqdm"):
        try:
            __import__(module)
        except ImportError as error:
            problems.append(f"missing library {module}: {error} (pip install -r requirements.txt)")

    import requests
    from dotenv import load_dotenv

    load_dotenv(".env")
    llm_url = os.environ.get("ETRUE_LLM_URL")
    try:
        import torch

        if torch.cuda.is_available():
            print("GPU:", torch.cuda.get_device_name(0), "| bf16:", torch.cuda.is_bf16_supported())
        elif llm_url:
            # llama-server runs vision and text; NER (location) also runs on the CPU.
            print("WARNING: CUDA is not available; location runs on the CPU")
        else:
            problems.append("CUDA is not available")
    except ImportError:
        pass

    if llm_url:
        try:
            from stages import MODELS
            from stages.qwen import use_served_model

            server = use_served_model()
            print(f"LLM server: OK ({MODELS['text']}, {server})")
        except Exception as error:
            problems.append(f"LLM server {llm_url}: {type(error).__name__}: {error}")

    try:
        import codecarbon
        from utils.timing import check_emissions_tracker

        carbon = check_emissions_tracker()
        gpu_count = carbon.get("gpu_count", 0)
        gpu_info = carbon.get("gpu_model") or f"{gpu_count} detected"
        country = carbon.get("country_iso_code") or "unknown"
        print(f"CodeCarbon: OK ({codecarbon.__version__} | GPU: {gpu_info} | country: {country})")
        if not gpu_count:
            print("WARNING: CodeCarbon detected no GPU via NVML; GPU energy will not be tracked")
    except ImportError:
        pass
    except Exception as error:
        problems.append(f"CodeCarbon: {type(error).__name__}: {error}")

    for path in (SOURCE / "train_val", SOURCE / "test", SOURCE / "train_val_output", SOURCE / "test_output", IDS):
        if not path.exists():
            problems.append(f"missing {path}")

    try:
        from stages.search_clients import api_keys, text_search

        provider, search = text_search()
        if provider != "Serper":
            print(f"WARNING: text search uses {provider}; set SERPER_API_KEY to use Serper")
        hits = search(requests.Session(), "flooding Hanoi Typhoon Yagi")
        if hits:
            keys = f"{len(api_keys('SERPER_API_KEY'))} key(s), " if provider == "Serper" else ""
            print(f"{provider}: OK ({keys}{len(hits)} results, e.g. {hits[0]['url']})")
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

    vision_key = os.environ.get("GOOGLE_CLOUD_VISION_API_KEY")
    if not vision_key:
        # eTRUE_v3 was built without it, so it has no reverse-image search.
        problems.append("GOOGLE_CLOUD_VISION_API_KEY is not set (reverse-image search needs it)")
    else:
        # One real call (1 of the 1000 free units a month): a key that is set can still be
        # rejected, and the search stage would then run without reverse-image search (B2).
        try:
            from stages.search_clients import google_image_matches

            frame = next((SOURCE / "test_output").glob("*/*.jpeg"), None)
            if frame is None:
                problems.append("no keyframe to test Google Vision with")
            else:
                result = google_image_matches(requests.Session(), vision_key, [frame])
                if result["errors"]:
                    problems.append("Google Vision: " + "; ".join(result["errors"]))
                else:
                    print(f"Google Vision: OK ({len(result['pages'])} pages for {frame.as_posix()})")
        except Exception as error:
            problems.append(f"Google Vision: {type(error).__name__}: {error}")
    if not shutil.which("deno"):
        print("WARNING: deno is not installed; yt-dlp extracts YouTube without a JS runtime (some formats missing)")
    return problems


def incomplete_records(output):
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
