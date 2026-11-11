"""Shared per-record loop for enrichment stages.

Every stage reads a sidecar, updates it and writes it back. The runner adds
what each stage used to lack: one failing record no longer aborts the stage,
``resume`` skips records whose stage already succeeded, batches fall back to
single records when they fail, and rewriting a stage marks the results of
later stages as stale so partial re-runs are visible in the audit.
"""

import logging
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from stages import PIPELINE_STAGES
from utils.errors import StopRun
from utils.files import now, read_json, write_json
from utils.records import sidecar_path

log = logging.getLogger("etrue")

# Stage names whose stage_results key differs from the stage name.
RESULT_KEYS = {"match": "local_visual_matching", "transcript": "asr"}
INCOMPLETE_STATUSES = {"error", "parse_error", "partial"}
MAX_CONSECUTIVE_FAILURES = 20


def result_key(stage):
    return RESULT_KEYS.get(stage, stage)


def is_complete(extra, stage):
    result = (extra.get("stage_results") or {}).get(result_key(stage))
    return (
        isinstance(result, dict)
        and result.get("status") not in INCOMPLETE_STATUSES
        and not result.get("stale_after")
    )


def mark_downstream_stale(extra, stage):
    """Flag results of later stages that were computed from the previous output."""
    if stage not in PIPELINE_STAGES:
        return
    results = extra.get("stage_results") or {}
    for later in PIPELINE_STAGES[PIPELINE_STAGES.index(stage) + 1 :]:
        result = results.get(result_key(later))
        if isinstance(result, dict):
            result["stale_after"] = stage


def save_sidecar(stage, path, extra):
    results = extra.get("stage_results") or {}
    current = results.get(result_key(stage))
    if isinstance(current, dict):
        current.pop("stale_after", None)
    mark_downstream_stale(extra, stage)
    write_json(path, extra)


class StageAborted(RuntimeError):
    pass


class _Progress:
    def __init__(self, stage, total):
        self.stage, self.total = stage, total
        self.done = self.failed = self.consecutive = 0
        self.started = time.monotonic()
        self.lock = threading.Lock()

    def update(self, failed, error=None):
        with self.lock:
            self._update(failed, error)

    def _update(self, failed, error):
        self.done += 1
        if failed:
            self.failed += 1
            self.consecutive += 1
            if self.consecutive >= MAX_CONSECUTIVE_FAILURES:
                raise StageAborted(
                    f"{self.stage}: {self.consecutive} consecutive records failed; last error: {error}"
                )
        else:
            self.consecutive = 0
        if self.done % 10 == 0 or self.done == self.total:
            elapsed = time.monotonic() - self.started
            log.info(
                "%s %d/%d (%d failed, %.1fs/record)",
                self.stage, self.done, self.total, self.failed, elapsed / self.done,
            )


def _free_cuda_cache():
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _record_failure(stage, path, error):
    # Reload so a partially updated sidecar is never written.
    extra = read_json(path)
    extra.setdefault("stage_results", {})[result_key(stage)] = {
        "status": "error",
        "error": (type(error).__name__ + ": " + str(error))[:500],
        "generated_at": now(),
    }
    save_sidecar(stage, path, extra)
    log.warning("%s failed for %s: %s", stage, path.stem, error)


def _process(stage, process, batch, progress, shared_seconds=0.0):
    """Process ``batch``; on failure retry its records one by one.

    Each record's stage result gets ``elapsed_seconds``: its share of the batch time
    (GPU batches split evenly) plus its share of the stage's ``shared_seconds``.
    """
    started = time.monotonic()
    try:
        process([(record, extra) for record, _, extra in batch])
    except (StageAborted, ImportError, StopRun):
        # A missing library or an unusable API key is a setup error, not a per-record
        # failure; the record is left unchanged so --resume processes it again.
        raise
    except Exception as error:
        _free_cuda_cache()
        if len(batch) == 1:
            _record_failure(stage, batch[0][1], error)
            progress.update(True, error)
            return
        log.warning("%s batch failed (%s); retrying records one by one", stage, error)
        for record, path, _ in batch:
            _process(stage, process, [(record, path, read_json(path))], progress, shared_seconds)
        return
    elapsed = (time.monotonic() - started) / len(batch) + shared_seconds
    for _, path, extra in batch:
        result = (extra.get("stage_results") or {}).get(result_key(stage))
        if isinstance(result, dict):
            result["elapsed_seconds"] = round(elapsed, 3)
        save_sidecar(stage, path, extra)
        progress.update(False)


def pending_records(stage, records, output, resume):
    """Return (record, path, sidecar) for records that still need ``stage``."""
    pending = []
    for record in records:
        path = sidecar_path(output, record["claim_id"])
        extra = read_json(path)
        if not (resume and is_complete(extra, stage)):
            pending.append((record, path, extra))
    skipped = len(records) - len(pending)
    if skipped:
        log.info("%s: skipping %d records that already completed", stage, skipped)
    return pending


def run_records(
    stage, records, output, process, *, batch_size=1, workers=1, resume=False, pending=None,
    shared_seconds=0.0,
):
    """Run ``process(items)`` over sidecars, where items are (record, sidecar) pairs.

    ``process`` mutates the sidecars in place; the runner writes them. Use
    ``batch_size`` for GPU batching and ``workers`` for I/O-bound stages.
    ``shared_seconds`` is work done once for all records before this loop (such as
    CLIP embedding); it is split evenly into each record's ``elapsed_seconds``.
    """
    if pending is None:
        pending = pending_records(stage, records, output, resume)
    progress = _Progress(stage, len(pending))
    share = shared_seconds / len(pending) if pending else 0.0
    batches = [pending[index : index + batch_size] for index in range(0, len(pending), batch_size)]
    if workers > 1:
        executor = ThreadPoolExecutor(max_workers=workers)
        try:
            futures = [
                executor.submit(_process, stage, process, batch, progress, share) for batch in batches
            ]
            for future in futures:
                future.result()
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
    else:
        for batch in batches:
            _process(stage, process, batch, progress, share)
    return {"processed": progress.done, "failed": progress.failed}


def each_record(process_one):
    """Adapt a per-record function ``process_one(record, extra)`` for run_records."""

    def process(items):
        for record, extra in items:
            process_one(record, extra)

    return process
