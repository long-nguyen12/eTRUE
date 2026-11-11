"""Score verification runs against the original TRUE ratings.

Ratings are read only here, after verification, and never enter prompts. They map onto
TRUE/FALSE through pipeline.assessment.LABEL_COMPOSITION. No rating maps to NEI, so a
predicted NEI counts as wrong for accuracy and recall and is reported as the NEI rate;
decided_accuracy scores only the records where the run committed to TRUE or FALSE.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from utils.files import write_json

from .assessment import LABEL_COMPOSITION
from .dataset import list_test_ids

GOLD_LABELS = ("TRUE", "FALSE")
PREDICTED_LABELS = ("TRUE", "FALSE", "NEI")
RATING_LABELS = {
    rating: label for label, ratings in LABEL_COMPOSITION.items() for rating in ratings
}
COMPLETED_STATUSES = {"ok", "partial"}


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _ratio(part, whole):
    return round(part / whole, 4) if whole else None


def score(rows):
    """Metrics for (gold, predicted) pairs: gold TRUE/FALSE, predicted TRUE/FALSE/NEI."""
    confusion = {gold: dict.fromkeys(PREDICTED_LABELS, 0) for gold in GOLD_LABELS}
    for gold, predicted in rows:
        confusion[gold][predicted if predicted in PREDICTED_LABELS else "NEI"] += 1
    total = len(rows)
    correct = sum(confusion[label][label] for label in GOLD_LABELS)
    abstained = sum(confusion[gold]["NEI"] for gold in GOLD_LABELS)
    per_class, f1_scores = {}, []
    for label in GOLD_LABELS:
        hits = confusion[label][label]
        predicted = sum(confusion[gold][label] for gold in GOLD_LABELS)
        support = sum(confusion[label].values())
        precision = hits / predicted if predicted else 0.0
        recall = hits / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1_scores.append(f1)
        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }
    return {
        "records": total,
        "accuracy": _ratio(correct, total),
        "macro_f1": round(sum(f1_scores) / len(f1_scores), 4) if total else None,
        "nei_rate": _ratio(abstained, total),
        "decided_accuracy": _ratio(correct, total - abstained),
        "per_class": per_class,
        "confusion": confusion,
    }


def gold_labels(dataset_root, claim_ids):
    """Map each record's TRUE rating onto TRUE/FALSE; unmapped ratings are counted, not scored."""
    gold, unmapped = {}, Counter()
    for claim_id in claim_ids:
        rating = _read(Path(dataset_root) / (claim_id + ".json")).get("rating")
        label = RATING_LABELS.get(rating)
        if label in GOLD_LABELS:
            gold[claim_id] = (rating, label)
        else:
            unmapped[str(rating)] += 1
    return gold, unmapped


def load_results(run_dir):
    results = {}
    for path in sorted((Path(run_dir) / "results").glob("*.json")):
        result = _read(path)
        results[str(result.get("claim_id") or path.stem)] = result
    return results


def evaluate(results, gold, claim_ids):
    """Score results for claim_ids. Technical errors count as NEI in "all" and are left out
    of "completed"; records without a result are listed as missing, not scored."""
    rows, completed, by_rating = [], [], defaultdict(list)
    statuses, missing = Counter(), []
    for claim_id in claim_ids:
        result = results.get(claim_id)
        if result is None:
            missing.append(claim_id)
            continue
        rating, label = gold[claim_id]
        pair = (label, result.get("verdict"))
        statuses[str(result.get("status"))] += 1
        rows.append(pair)
        by_rating[rating].append(pair)
        if result.get("status") in COMPLETED_STATUSES:
            completed.append(pair)
    return {
        "records": len(claim_ids),
        "scored": len(rows),
        "missing": missing,
        "statuses": dict(sorted(statuses.items())),
        "all": score(rows),
        "completed": score(completed),
        "by_rating": {
            rating: {key: metrics[key] for key in ("records", "accuracy", "nei_rate")}
            for rating, metrics in ((rating, score(pairs)) for rating, pairs in sorted(by_rating.items()))
        },
    }


def run_info(run_dir, results):
    report_path = Path(run_dir) / "batch_report.json"
    report = _read(report_path) if report_path.is_file() else {}
    return {
        "run": str(run_dir),
        "model": report.get("model")
        or ", ".join(sorted({str(r.get("model")) for r in results.values()})),
        "evidence_models": dict(Counter(str(r.get("evidence_model")) for r in results.values())),
        "context_tokens": report.get("context_tokens"),
        "dtype": report.get("dtype"),
        "evidence_dir": report.get("evidence_dir"),
    }


def _print_table(title, rows):
    print("\n" + title)
    header = "%-40s %-22s %7s %8s %8s %7s %9s %6s" % (
        "run", "model", "scored", "accuracy", "macroF1", "NEI", "decided", "errors"
    )
    print(header)
    print("-" * len(header))
    for info, evaluation in rows:
        metrics = evaluation["all"]
        print("%-40s %-22s %7d %8s %8s %7s %9s %6d" % (
            info["run"][-40:], str(info["model"])[-22:], evaluation["scored"],
            metrics["accuracy"], metrics["macro_f1"], metrics["nei_rate"],
            metrics["decided_accuracy"], evaluation["statuses"].get("error", 0),
        ))
    for info, evaluation in rows:
        confusion = evaluation["all"]["confusion"]
        print("  %s confusion (gold -> predicted TRUE/FALSE/NEI): TRUE %s, FALSE %s" % (
            info["run"][-40:],
            [confusion["TRUE"][label] for label in PREDICTED_LABELS],
            [confusion["FALSE"][label] for label in PREDICTED_LABELS],
        ))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="Run output directories (with results/)")
    parser.add_argument("--dataset", type=Path, default=Path("data/TRUE_Dataset/test"))
    parser.add_argument("--output", type=Path, help="Also write the comparison to this JSON file")
    parser.add_argument(
        "--ids", type=Path, help="Score only these test claim IDs, e.g. data/eTRUE_filtered/kept_ids.txt"
    )
    args = parser.parse_args(argv)

    claim_ids = list_test_ids(args.dataset, ids_file=args.ids)
    selection = {"ids_file": str(args.ids) if args.ids else None}
    gold, unmapped = gold_labels(args.dataset, claim_ids)
    labelled = [claim_id for claim_id in claim_ids if claim_id in gold]
    runs = []
    for run_dir in args.runs:
        results = load_results(run_dir)
        info = run_info(run_dir, results)
        evaluation = evaluate(results, gold, labelled)
        write_json(Path(run_dir) / "evaluation.json", {
            **info, **selection, "unmapped_ratings": dict(unmapped), **evaluation,
        })
        runs.append((info, results, evaluation))
    _print_table(
        "Each run on its own results (%d labelled records)" % len(labelled),
        [(info, evaluation) for info, _, evaluation in runs],
    )

    comparison = None
    if len(runs) > 1:
        # Compare runs only on records that every run has scored.
        common = [c for c in labelled if all(c in results for _, results, _ in runs)]
        comparison = {
            "common_records": len(common),
            "runs": [{**info, **evaluate(results, gold, common)} for info, results, _ in runs],
        }
        _print_table(
            "Runs compared on the %d records all of them scored" % len(common),
            [(row, row) for row in comparison["runs"]],
        )
    if args.output:
        write_json(args.output, {
            "dataset": str(args.dataset),
            **selection,
            "unmapped_ratings": dict(unmapped),
            "runs": [{**info, **evaluation} for info, _, evaluation in runs],
            "comparison": comparison,
        })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
