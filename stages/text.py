import json
import logging
import time

from stages import MODELS
from stages.runner import pending_records, run_records
from stages.text_grounding import build_text_grounding
from stages.text_prompts import COMMON_RULES, TEXT_PROMPT_JOBS
from stages.text_validation import apply_text_analysis, reset_text_analysis
from utils.model_output import parse_json_output

log = logging.getLogger("etrue")

DEFAULT_MAX_INPUT_TOKENS = 8192


def parse_job_output(job, generated):
    log.debug("text %s model output: %s", job["name"], generated)
    try:
        analysis = parse_json_output(generated)
        if isinstance(analysis, list) and len(analysis) == 1:
            analysis = analysis[0]
        if not isinstance(analysis, dict):
            raise ValueError("Model output is not a JSON object")
        return {
            "status": "ok",
            "analysis": {field: analysis.get(field) for field in job["fields"]},
            "model": MODELS["text"],
        }
    except (ValueError, json.JSONDecodeError) as error:
        return {
            "status": "parse_error",
            "raw_output": generated,
            "error": str(error),
            "model": MODELS["text"],
        }


def generate_job_results(model, job, evidence_texts):
    """Run one prompt job over several evidence texts in a single batch."""
    budget = job.get("max_input_tokens", DEFAULT_MAX_INPUT_TOKENS)
    results = [None] * len(evidence_texts)
    batch = []
    for index, evidence in enumerate(evidence_texts):
        prompt = model.text_prompt(COMMON_RULES, job["instructions"] + "\n\nEVIDENCE:\n" + evidence)
        if budget and model.count_tokens(prompt) > budget:
            results[index] = {
                "status": "error",
                "analysis": {},
                "model": MODELS["text"],
                "error": "Prompt exceeds the input token budget; no text was truncated",
            }
        else:
            batch.append((index, prompt))
    outputs = model.generate_text([prompt for _, prompt in batch], job["max_new_tokens"])
    for (index, _), generated in zip(batch, outputs):
        results[index] = parse_job_output(job, generated)
    return results


def generate_text_results(model, groundings):
    """Run every prompt job for a batch of (grounding_text, event_grounding_text)."""
    analyses = [{} for _ in groundings]
    parts = [{} for _ in groundings]
    for job in TEXT_PROMPT_JOBS:
        evidence_texts = []
        for index, (grounding_text, event_grounding_text) in enumerate(groundings):
            evidence = grounding_text if job["evidence"] == "full" else event_grounding_text
            if job["name"] == "motivation":
                provisional = {
                    field: analyses[index][field]
                    for field in TEXT_PROMPT_JOBS[0]["fields"]
                    if field in analyses[index]
                }
                if provisional:
                    evidence += "\n\nPROVISIONAL PROVENANCE/SOURCE:\n" + json.dumps(
                        provisional, ensure_ascii=False
                    )
            evidence_texts.append(evidence)
        started = time.monotonic()
        job_results = generate_job_results(model, job, evidence_texts)
        # Each record's share of this batched job, so time can be attributed per pillar.
        share = round((time.monotonic() - started) / len(groundings), 3)
        for index, result in enumerate(job_results):
            result["elapsed_seconds"] = share
            parts[index][job["name"]] = result
            if result["status"] == "ok":
                analyses[index].update(result["analysis"])

    results = []
    for analysis, record_parts in zip(analyses, parts):
        if all(part["status"] == "ok" for part in record_parts.values()):
            status = "ok"
        else:
            status = "partial" if analysis else "parse_error"
        results.append(
            {"status": status, "analysis": analysis, "parts": record_parts, "model": MODELS["text"]}
        )
    return results


def run(records, output, *, model=None, batch_size=4, resume=False):
    def process(items):
        from stages.qwen import shared_qwen

        groundings = [build_text_grounding(record, extra) for record, extra in items]
        results = generate_text_results(model or shared_qwen(MODELS["text"]), groundings)
        for (_, extra), (grounding_text, event_text), result in zip(items, groundings, results):
            reset_text_analysis(extra)
            if result["analysis"]:
                apply_text_analysis(extra, result["analysis"], grounding_text, event_text)
            extra.setdefault("stage_results", {})["text"] = result

    pending = pending_records("text", records, output, resume)
    # Similar prompt lengths in one batch waste less padding.
    pending.sort(key=lambda item: len(json.dumps(build_text_grounding(item[0], item[2]))))
    return run_records("text", records, output, process, batch_size=batch_size, pending=pending)
