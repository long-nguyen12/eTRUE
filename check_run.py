"""Check a verifier run, then score it with pipeline.evaluate. Everything is printed.

    python check_run.py RUN [OTHER_RUN ...] [--output FILE]

RUN is checked: normalize and vision errors, and evidence types. Every run is then scored; with
more than one run, RUN is the reference for the paired comparison (e.g. the full run before its
ablations).
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from pipeline.evaluate import main as evaluate

EVIDENCE_TYPES = ("keyframe_analysis", "retrieved_page", "archive_record", "geocoder_result", "image_candidate")


def print_status(run):
    report = json.loads((run / "batch_report.json").read_text(encoding="utf-8"))
    records = report["records"]
    print(f"== {run}: {len(records)} records, model {report['model']}, "
          f"ablated {report.get('ablated_pillars') or '-'}, resumed {report['resumed_records']}")
    print("status:", dict(Counter(r["status"] for r in records)),
          "| verdict:", dict(Counter(r["verdict"] for r in records)))
    return records


def print_errors(records):
    for stage in ("normalize", "vision"):
        # Dimensions set to null are warnings; the record still runs.
        rows = [(r["claim_id"], e["message"]) for r in records for e in r["errors"]
                if e.get("stage") == stage and "not copied" not in e.get("message", "")]
        print(f"{stage} errors: {len(rows)}")
        for claim_id, message in rows:
            print(f"   {claim_id}: {message[:110]}")


def print_evidence(run):
    folder = run / "evidence"
    if not folder.is_dir():
        print("no evidence/ folder (a --reuse-evidence run)")
        return
    records = [json.loads(p.read_text(encoding="utf-8"))["evidence"] for p in folder.glob("*.json")]
    count = lambda test: sum(any(test(e) for e in items) for items in records)
    print(len(records), "records with evidence")
    for kind in EVIDENCE_TYPES:
        print(f"  {kind}: {count(lambda e: e['type'] == kind)}")
    print("  image match from the thumbnail:", count(lambda e: e["type"] == "image_candidate"
          and any(str(m).startswith("thumbnail") for m in e.get("matched_frames") or [])))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="Run to check; the reference when comparing")
    parser.add_argument("others", nargs="*", type=Path, help="Runs to score and compare with RUN")
    parser.add_argument("--output", type=Path, help="Also write the comparison to this JSON file")
    args = parser.parse_args(argv)

    print_errors(json.loads((args.run / "batch_report.json").read_text(encoding="utf-8"))["records"])
    print_evidence(args.run)
    for other in args.others:
        print_status(other)
    print()
    return evaluate([str(run) for run in (args.run, *args.others)]
                    + (["--output", str(args.output)] if args.output else []))


if __name__ == "__main__":
    raise SystemExit(main())
