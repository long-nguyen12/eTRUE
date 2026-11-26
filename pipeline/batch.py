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
    return {
        "claim": None,
        "verdict": "NEI",
        "explanation": "Verification could not be completed because the " + stage + " step failed.",
        "status": "error",
        "errors": [{"stage": stage, "message": str(error)[:500]}],
    }


def _finished_result(path, model, ablate):
    try:
        result = read_json(path)
    except (OSError, ValueError):
        return None
    if (
        result.get("status") in FINISHED_STATUSES
        and result.get("model") == model
        and result.get("ablated_pillars", []) == ablate
    ):
        return result
    return None


def _verify_record(
    record, dataset_root, output_dir, model_cache, runtime, evidence_dir, pillars_dir, ablate
):
    try:
        payload = load_record(dataset_root, record)
    except Exception as error:
        # An unreadable record gets its own error result; never reuse another record's.
        return input_error_result(error)
    snapshot = None
    snapshot_dir = pillars_dir or evidence_dir
    if snapshot_dir is not None:
        stage = "pillars" if pillars_dir else "evidence"
        try:
            snapshot = read_json(snapshot_dir / (record + ".json"))
        except (OSError, ValueError) as error:
            # Never fall back to fresh retrieval: compared runs must judge identical evidence.
            return input_error_result(error, stage)
        if pillars_dir is None:
            if "component_results" in snapshot:
                # A pillar snapshot also holds the geocoder results and pillar errors of its run.
                return input_error_result("Use an evidence/ folder with --reuse-evidence", stage)
        elif "component_results" not in snapshot:
            return input_error_result("Snapshot holds no pillar results", stage)
    return verify_claim(
        payload,
        work_dir=output_dir / "assets" / record,
        model_cache=Path(model_cache),
        runtime=runtime,
        evidence=snapshot,
        save_evidence=None if snapshot else output_dir / "evidence" / (record + ".json"),
        save_pillars=None if pillars_dir else output_dir / "pillars" / (record + ".json"),
        ablate=ablate,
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
    pillars_dir: Path | None = None,
    ablate=(),
) -> dict:
    dataset_root = Path(dataset_root).resolve()
    output_dir = Path(output_dir).resolve()
    evidence_dir = Path(evidence_dir).resolve() if evidence_dir else None
    pillars_dir = Path(pillars_dir).resolve() if pillars_dir else None
    ablate = sorted(set(ablate or ()))
    if evidence_dir is None and pillars_dir is None:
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
        "pillars_dir": str(pillars_dir) if pillars_dir else None,
        "ablated_pillars": ablate,
        "ids_file": str(ids_file) if ids_file else None,
        "processed_records": 0,
        "resumed_records": 0,
        "started_at": now(),
        "records": [],
    }
    try:
        runtime.load_text()  # a model or CUDA setup error stops the batch here
        report["llm_server"] = runtime.server_model
        for index, record in enumerate(items, 1):
            result_file = output_dir / "results" / (record + ".json")
            result = (
                _finished_result(result_file, runtime.model_name, ablate) if resume else None
            )
            resumed = result is not None
            if not resumed:
                result = _verify_record(
                    record, dataset_root, output_dir, model_cache, runtime,
                    evidence_dir, pillars_dir, ablate,
                )
                result["claim_id"] = record
                result["model"] = runtime.model_name
                result["ablated_pillars"] = ablate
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
