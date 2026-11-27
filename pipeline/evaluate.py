import argparse
import json
from collections import Counter, defaultdict
from math import comb
from pathlib import Path
from urllib.parse import urlsplit

from utils.files import write_json

from .assessment import LABEL_COMPOSITION
from .dataset import list_test_ids

GOLD_LABELS = ("TRUE", "FALSE")
PREDICTED_LABELS = ("TRUE", "FALSE", "NEI")
RATING_LABELS = {
    rating: label for label, ratings in LABEL_COMPOSITION.items() for rating in ratings
}
COMPLETED_STATUSES = {"ok", "partial"}
# Fixed explanations written by assessment.judge_claim when a finding's citations do not hold;
# any other explanation is the agent's own wording.
RULE_REASONS = (
    "Supporting and refuting evidence remain in conflict",
    "Insufficient independently grounded evidence",
)


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _ratio(part, whole):
    return round(part / whole, 4) if whole else None


def score(rows):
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
    gold, unmapped, hosts = {}, Counter(), {}
    for claim_id in claim_ids:
        record = _read(Path(dataset_root) / (claim_id + ".json"))
        rating = record.get("rating")
        # Host of the fact-check article the record came from, for the leak check only.
        host = urlsplit(str(record.get("url") or "")).hostname or ""
        hosts[claim_id] = host.lower().removeprefix("www.")
        label = RATING_LABELS.get(rating)
        if label in GOLD_LABELS:
            gold[claim_id] = (rating, label)
        else:
            unmapped[str(rating)] += 1
    return gold, unmapped, hosts


def load_results(run_dir):
    results = {}
    for path in sorted((Path(run_dir) / "results").glob("*.json")):
        result = _read(path)
        results[str(result.get("claim_id") or path.stem)] = result
    return results


def evaluate(results, gold, claim_ids):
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


def _unknown_reason(assessment):
    prior = assessment.get("prior_status", "unknown")
    if prior != "unknown":
        return "citations did not hold for " + prior
    explanation = assessment.get("prior_explanation", assessment.get("explanation")) or ""
    return next(
        (reason for reason in RULE_REASONS if explanation.startswith(reason)),
        "agent returned unknown",
    )


def diagnose(results, gold, claim_ids, hosts):
    proposed, gate, gate_correct = [], Counter(), Counter()
    statuses, reviews = defaultdict(Counter), Counter()
    nei_reasons, error_stages = Counter(), Counter()
    pages, nei, nei_without_pages = [], 0, 0
    leaks = {"url": [], "mention": []}
    for claim_id in claim_ids:
        result = results.get(claim_id)
        if result is None:
            continue
        for stage in {str(e.get("stage")) for e in result.get("errors") or []}:
            error_stages[stage] += 1
        evidence = result.get("evidence") or []
        host = hosts.get(claim_id)
        if host:
            if any(
                host in str(e.get(key) or "").lower()
                for e in evidence for key in ("source", "final_url", "canonical_url")
            ):
                leaks["url"].append(claim_id)
            if any(host.split(".")[0] in str(e.get("observation")).casefold() for e in evidence):
                leaks["mention"].append(claim_id)
        if result.get("status") not in COMPLETED_STATUSES:
            continue
        label, final = gold[claim_id][1], result.get("verdict")
        page_count = sum(e.get("type") == "retrieved_page" for e in evidence)
        pages.append(page_count)
        if result.get("proposed_verdict"):
            proposed.append((label, result["proposed_verdict"]))
            if result["proposed_verdict"] != final:
                change = result["proposed_verdict"] + " -> " + str(final)
                gate[change] += 1
                gate_correct[change] += result["proposed_verdict"] == label
        unknown = set()
        for component in result.get("component_results") or []:
            assessments = {"core": component["core_assessment"], **component["pillar_assessments"]}
            for pillar, assessment in assessments.items():
                status = assessment["status"]
                statuses[pillar][status] += 1
                prior = assessment.get("prior_status", status)
                if prior != status:
                    reviews[pillar + ": " + prior + " -> " + status] += 1
                # An unknown provenance only blocks the verdict when the claim requires it.
                if status == "unknown" and (
                    pillar != "provenance" or component.get("provenance_required", True)
                ):
                    unknown.add(pillar + ": " + _unknown_reason(assessment))
        if final == "NEI":
            nei += 1
            nei_without_pages += not page_count
            nei_reasons.update(unknown)
    return {
        # The verdict agent's label before the grounding check, on completed results.
        "proposed": score(proposed),
        "gate_changes": {
            change: {"records": count, "proposed_correct": gate_correct[change]}
            for change, count in gate.most_common()
        },
        "assessment_statuses": {pillar: dict(counts) for pillar, counts in statuses.items()},
        "review_changes": dict(reviews.most_common()),
        "nei_records": nei,
        # Records counted once per reason; one NEI record can have several.
        "nei_unknown_reasons": dict(nei_reasons.most_common()),
        "error_stages": dict(error_stages.most_common()),
        "retrieved_pages": {
            "mean": round(sum(pages) / len(pages), 2) if pages else None,
            "records_without": sum(not count for count in pages),
            "nei_records_without": nei_without_pages,
        },
        "factcheck_leaks": leaks,
    }


def _print_diagnostics(info, evaluation, diagnostics):
    print("\nDiagnostics: " + info["run"][-60:])
    gated, proposed = evaluation["completed"], diagnostics["proposed"]
    for name, metrics in (("after gate", gated), ("before gate", proposed)):
        print("  %-11s records=%s accuracy=%s macroF1=%s NEI=%s" % (
            name, metrics["records"], metrics["accuracy"], metrics["macro_f1"], metrics["nei_rate"],
        ))
    for change, row in diagnostics["gate_changes"].items():
        print("  gate %s: %d records, %d had a correct proposal" % (
            change, row["records"], row["proposed_correct"],
        ))
    print("  NEI records: %d; unknown assessments behind them:" % diagnostics["nei_records"])
    for reason, count in list(diagnostics["nei_unknown_reasons"].items())[:10]:
        print("    %4d  %s" % (count, reason))
    pages = diagnostics["retrieved_pages"]
    print("  retrieved pages: mean %s, none in %d records (%d of them NEI)" % (
        pages["mean"], pages["records_without"], pages["nei_records_without"],
    ))
    print("  records with errors by stage: %s" % (diagnostics["error_stages"] or "none"))
    leaks = diagnostics["factcheck_leaks"]
    print("  fact-check source leaks: %d by URL, %d by mention" % (
        len(leaks["url"]), len(leaks["mention"]),
    ))


def paired_changes(reference, results, gold, claim_ids, ablated):
    transitions, pillar_statuses = Counter(), Counter()
    fixed = broken = 0
    for claim_id in claim_ids:
        before, after = reference[claim_id].get("verdict"), results[claim_id].get("verdict")
        if before == after:
            continue
        transitions[str(before) + " -> " + str(after)] += 1
        label = gold[claim_id][1]
        fixed += after == label
        broken += before == label
        # What the excluded pillars had found in the reference run, once per record.
        pillar_statuses.update({
            pillar + ": " + component["pillar_assessments"][pillar]["status"]
            for component in reference[claim_id].get("component_results") or []
            for pillar in ablated
        })
    # Exact two-sided McNemar test on the records only one of the two runs got right.
    discordant = fixed + broken
    tail = sum(comb(discordant, k) for k in range(min(fixed, broken) + 1)) / 2 ** discordant
    return {
        "changed": sum(transitions.values()),
        "fixed": fixed,
        "broken": broken,
        "mcnemar_p": round(min(1.0, 2 * tail), 4),
        "transitions": dict(transitions.most_common()),
        "reference_pillar_statuses": dict(pillar_statuses.most_common()),
    }


def _print_changes(reference, rows):
    print("\nVerdict changes against " + reference["run"][-60:])
    header = "%-40s %-24s %7s %5s %6s %8s" % (
        "run", "excluded pillars", "changed", "fixed", "broken", "p"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        changes = row["against_first"]
        print("%-40s %-24s %7d %5d %6d %8s" % (
            row["run"][-40:], ",".join(row["ablated_pillars"])[-24:] or "-",
            changes["changed"], changes["fixed"], changes["broken"], changes["mcnemar_p"],
        ))
        details = {**changes["transitions"], **changes["reference_pillar_statuses"]}
        if details:
            print("  " + ", ".join("%s: %d" % item for item in details.items()))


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
        "ablated_pillars": report.get("ablated_pillars") or [],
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
        # The TRUE paper's protocol: completed records only, TRUE as the positive class.
        completed, true = evaluation["completed"], evaluation["completed"]["per_class"]["TRUE"]
        print("  %s paper metrics on %d completed records: Acc %s, Recall %s, Prec %s, F1 %s" % (
            info["run"][-40:], completed["records"], completed["accuracy"],
            true["recall"], true["precision"], true["f1"],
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
    gold, unmapped, hosts = gold_labels(args.dataset, claim_ids)
    labelled = [claim_id for claim_id in claim_ids if claim_id in gold]
    runs = []
    for run_dir in args.runs:
        results = load_results(run_dir)
        info = run_info(run_dir, results)
        evaluation = evaluate(results, gold, labelled)
        evaluation["diagnostics"] = diagnose(results, gold, labelled, hosts)
        write_json(Path(run_dir) / "evaluation.json", {
            **info, **selection, "unmapped_ratings": dict(unmapped), **evaluation,
        })
        runs.append((info, results, evaluation))
    _print_table(
        "Each run on its own results (%d labelled records)" % len(labelled),
        [(info, evaluation) for info, _, evaluation in runs],
    )
    for info, _, evaluation in runs:
        _print_diagnostics(info, evaluation, evaluation["diagnostics"])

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
        # The first run is the reference, e.g. the full pipeline in a pillar ablation.
        for row, (_, results, _) in zip(comparison["runs"][1:], runs[1:]):
            row["against_first"] = paired_changes(
                runs[0][1], results, gold, common, row["ablated_pillars"]
            )
        _print_changes(comparison["runs"][0], comparison["runs"][1:])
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
