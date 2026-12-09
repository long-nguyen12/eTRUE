import argparse
import importlib
import logging
import time
from pathlib import Path

from stages import ALL_STAGES, PIPELINE_STAGES
from utils.cache import configure_cache
from utils.files import now
from utils.llm_server import server_url
from utils.records import selected_records
from utils.timing import log_run, track_emissions

log = logging.getLogger("etrue")

# Stages that share one loaded Qwen model (see stages/qwen.py).
QWEN_STAGES = {"vision", "text", "factcheck"}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=PIPELINE_STAGES + ("all",), help="all runs every stage except factcheck"
    )
    parser.add_argument("--source", type=Path, default=Path("data/TRUE_Dataset"))
    parser.add_argument("--output", type=Path, default=Path("data/eTRUE"))
    parser.add_argument("--ids", default="all", help="ID file or 'all' (default: all records)")
    parser.add_argument("--limit", type=int, default=None, help="Limit the number of records to process")
    parser.add_argument("--force", action="store_true", help="Overwrite existing bootstrap fields")
    parser.add_argument(
        "--resume", action="store_true",
        help="Skip records whose stage result already succeeded and is not stale",
    )
    parser.add_argument("--batch-size", type=int, default=8, help="Records per GPU batch (vision, text, factcheck)")
    parser.add_argument("--workers", type=int, default=8, help="Parallel records for web; search uses half")
    parser.add_argument("--cache", type=Path, default=None, help="Network cache file (default: OUTPUT/cache/network.sqlite)")
    parser.add_argument("--no-cache", action="store_true", help="Always call network services")
    parser.add_argument("--verbose", action="store_true", help="Log raw model outputs")
    return parser.parse_args(argv)


def dataset_records(args):
    records = selected_records(args.source, args.ids)
    annotations = args.output / "annotations"
    present = {path.stem for path in annotations.glob("*.json")}
    if not present:
        raise FileNotFoundError(f"No sidecars in {annotations}; run etrue_build.py first")
    missing = [record["claim_id"] for record in records if record["claim_id"] not in present]
    if missing and args.ids != "all":
        raise FileNotFoundError(
            f"{len(missing)} IDs from {args.ids} have no sidecar in {annotations}, e.g. {missing[:5]}"
        )
    if missing:
        # A dataset built with etrue_build.py --ids holds only part of the source.
        log.info("%d source records are not part of the dataset in %s", len(missing), args.output)
        records = [record for record in records if record["claim_id"] in present]
    return records[: args.limit] if args.limit else records


def run_stage(stage, args, records):
    log.info("starting %s for %d records", stage, len(records))
    module = importlib.import_module("stages." + stage)
    resume = {"resume": args.resume}
    if stage == "bootstrap":
        return module.run(records, args.source, args.output, args.force, **resume)
    if stage == "vision":
        return module.run(records, args.source, args.output, batch_size=args.batch_size, **resume)
    if stage in {"text", "factcheck"}:
        return module.run(records, args.output, batch_size=args.batch_size, **resume)
    if stage == "web":
        return module.run(records, args.output, workers=args.workers, **resume)
    if stage == "search":
        return module.run(records, args.source, args.output, workers=max(1, args.workers // 2), **resume)
    if stage in {"location", "geocode"}:
        return module.run(records, args.output, **resume)
    if stage in {"audit", "export"}:
        return module.run(records, args.output)
    raise ValueError("No runner for stage " + stage)


def main(argv=None):
    from dotenv import load_dotenv

    # As rebuild_etrue.py does: ETRUE_LLM_URL in .env must reach vision and text, not only the
    # stages that load .env themselves (web, search). Exported variables take precedence.
    load_dotenv()
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    for noisy in ("httpx", "urllib3", "filelock", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    configure_cache(None if args.no_cache else args.cache or args.output / "cache" / "network.sqlite")

    records = dataset_records(args)
    stage_names = ALL_STAGES if args.stage == "all" else (args.stage,)
    last_qwen_stage = next((name for name in reversed(stage_names) if name in QWEN_STAGES), None)
    llm = {}
    if server_url() and last_qwen_stage:
        from stages.qwen import use_served_model

        # Checks the server before the first stage runs.
        llm = {"llm_server": use_served_model()}
    try:
        for stage in stage_names:
            started_at, clock, status = now(), time.monotonic(), "error"
            emissions = {}
            try:
                with track_emissions(args.output, stage) as emissions:
                    run_stage(stage, args, records)
                    status = "ok"
            finally:
                wall_seconds = time.monotonic() - clock
                # Wall-clock of this invocation; per-record times are in the sidecars.
                log_run(
                    args.output, stage, started_at=started_at,
                    wall_seconds=wall_seconds, status=status,
                    records=len(records), resume=args.resume,
                    batch_size=args.batch_size, workers=args.workers,
                    **(llm if stage in QWEN_STAGES else {}),
                    **emissions,
                )
                if "energy_kwh" in emissions and "emissions_kg" in emissions:
                    log.info(
                        "finished %s (%s): %.1fs, %.6f kWh (gpu %.6f), %.6f kg CO2eq",
                        stage, status, wall_seconds,
                        emissions["energy_kwh"], emissions.get("gpu_energy_kwh", 0.0),
                        emissions["emissions_kg"],
                    )
            if stage == last_qwen_stage:
                from stages.qwen import release_qwen

                release_qwen()
    finally:
        configure_cache(None)


if __name__ == "__main__":
    main()
