import argparse
from pathlib import Path

from utils.cache import configure_cache
from utils.errors import StopRun

from .agents import PILLAR_PROMPTS
from .batch import run_true_test


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/TRUE_Dataset/test"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/verification/true_test"),
    )
    parser.add_argument(
        "--limit", type=int, help="Maximum test records (positive integer)"
    )
    parser.add_argument("--model-cache", type=Path, default=Path("data/eTRUE/models"))
    parser.add_argument(
        "--model",
        help="Multimodal model for text and vision, e.g. Qwen/Qwen3.5-4B or Qwen/Qwen3.5-9B "
        "(default: stages.MODELS['text'])",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Keep ok/partial results already written by the same model; rerun the rest",
    )
    reuse = parser.add_mutually_exclusive_group()
    reuse.add_argument(
        "--reuse-evidence",
        type=Path,
        help="Evidence snapshot folder of an earlier run (OUTPUT/evidence): skip retrieval and "
        "judge the same evidence; a missing snapshot is an error",
    )
    reuse.add_argument(
        "--reuse-pillars",
        type=Path,
        help="Pillar snapshot folder of an earlier run (OUTPUT/pillars): skip retrieval and the "
        "pillar agents and rerun only the verdict agent; a missing snapshot is an error",
    )
    parser.add_argument(
        "--ablate",
        nargs="+",
        choices=list(PILLAR_PROMPTS),
        default=[],
        help="Exclude these pillars' assessments from the verdict (ablation study)",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        help="Network cache file; share it between runs to reuse search results "
        "(default: OUTPUT/cache/network.sqlite)",
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="Always call network services"
    )
    parser.add_argument(
        "--ids",
        type=Path,
        help="Only these test claim IDs (one per line), e.g. data/eTRUE_filtered/kept_ids.txt",
    )
    args = parser.parse_args(argv)
    configure_cache(
        None if args.no_cache else args.cache or args.output_dir / "cache" / "network.sqlite"
    )
    try:
        run_true_test(
            args.dataset,
            output_dir=args.output_dir,
            model_cache=args.model_cache,
            limit=args.limit,
            model=args.model,
            resume=args.resume,
            evidence_dir=args.reuse_evidence,
            ids_file=args.ids,
            pillars_dir=args.reuse_pillars,
            ablate=args.ablate,
        )
    except (ImportError, StopRun):
        raise
    except Exception as error:
        print(f"Error: {error}")
        raise SystemExit(1)
    finally:
        configure_cache(None)


if __name__ == "__main__":
    main()
