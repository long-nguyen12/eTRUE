import time
from collections import Counter
from pathlib import Path

from stages.search_clients import text_search
from utils.files import now, read_json, write_json

from .dataset import list_test_ids, load_record
from .pipeline import verify_claim
from .runtime import CONTEXT_TOKENS, QwenRuntime, model_dtype

FINISHED_STATUSES = {"ok", "partial"}


def input_error_result(error, stage="input"):
    """Result for a record whose input could not be read, shaped like verify_claim errors."""
    return {
        "claim": None,
        "verdict": "NEI",
        "explanation": "Verification could not be completed because the " + stage + " step failed.",
        "status": "error",
        "errors": [{"stage": stage, "message": str(error)[:500]}],
    }


def _finished_result(path, model):
    """A completed result written earlier by the same model, or None to run the record."""
    try:
        result = read_json(path)
    except (OSError, ValueError):
        return None
    if result.get("status") in FINISHED_STATUSES and result.get("model") == model:
        return result
    return None


def _verify_record(record, dataset_root, output_dir, model_cache, runtime, evidence_dir):
    try:
        payload = load_record(dataset_root, record)
    except Exception as error:
        # An unreadable record gets its own error result; never reuse another record's.
        return input_error_result(error)
    snapshot = None
    if evidence_dir is not None:
        try:
            snapshot = read_json(evidence_dir / (record + ".json"))
        except (OSError, ValueError) as error:
            # Never fall back to fresh retrieval: compared runs must judge identical evidence.
            return input_error_result(error, "evidence")
    return verify_claim(
        payload,
        work_dir=output_dir / "assets" / record,
        model_cache=Path(model_cache),
        runtime=runtime,
        evidence=snapshot,
        save_evidence=None if snapshot else output_dir / "evidence" / (record + ".json"),
    )


def run_true_test(
    dataset_root: Path,
    *,
    output_dir: Path,
    model_cache: Path,
    limit=None,
    model: str | None = None,
    resume: bool = False,
    evidence_dir: Path | None = None,
    ids_file: Path | None = None,
) -> dict:
    """Verify the TRUE test split; each record's evidence is saved under output_dir/evidence.

    ids_file keeps only the listed test records (e.g. data/eTRUE_filtered/kept_ids.txt).

    resume keeps ok/partial results written earlier by the same model and reruns the rest.
    evidence_dir reuses another run's evidence snapshots, so only the pillar and verdict
    agents run and different models or budgets judge identical evidence.
    """
    dataset_root = Path(dataset_root).resolve()
    output_dir = Path(output_dir).resolve()
    evidence_dir = Path(evidence_dir).resolve() if evidence_dir else None
    if evidence_dir is None:
        from dotenv import load_dotenv

        load_dotenv()
        text_search()  # stop before loading the model when no search API key is configured
    items = list_test_ids(dataset_root, limit, ids_file)
    started = time.perf_counter()
    runtime = QwenRuntime(Path(model_cache), model)
    report = {
        "dataset": str(dataset_root),
        "model": runtime.model_name,
        "context_tokens": CONTEXT_TOKENS,
        "dtype": str(model_dtype()).removeprefix("torch."),
        "evidence_dir": str(evidence_dir) if evidence_dir else None,
        "ids_file": str(ids_file) if ids_file else None,
        "processed_records": 0,
        "resumed_records": 0,
        "started_at": now(),
        "records": [],
    }
    try:
        for index, record in enumerate(items, 1):
            result_file = output_dir / "results" / (record + ".json")
            result = _finished_result(result_file, runtime.model_name) if resume else None
            resumed = result is not None
            if not resumed:
                result = _verify_record(
                    record, dataset_root, output_dir, model_cache, runtime, evidence_dir
                )
                result["claim_id"] = record
                result["model"] = runtime.model_name
                write_json(result_file, result)
            report["records"].append(
                {
                    "claim_id": record,
                    "status": result["status"],
                    "verdict": result.get("verdict"),
                    "result_file": str(result_file),
                    "resumed": resumed,
                    "errors": result.get("errors", []),
                }
            )
            report.update(
                processed_records=len(report["records"]),
                resumed_records=report["resumed_records"] + resumed,
            )
            write_json(output_dir / "batch_report.json", report)
            print(
                "[{0}/{1}] {2}: {3}, verdict={4}{5}".format(
                    index,
                    len(items),
                    record,
                    result["status"],
                    result.get("verdict"),
                    " (resumed)" if resumed else "",
                ),
                flush=True,
            )
    finally:
        runtime.unload()
    report.update(
        finished_at=now(), elapsed_seconds=round(time.perf_counter() - started, 3)
    )
    write_json(output_dir / "batch_report.json", report)
    return report
