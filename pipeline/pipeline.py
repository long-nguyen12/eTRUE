import json
from pathlib import Path

from utils.errors import StopRun
from utils.files import now, write_json

from .assessment import analyze_component, empty_assessment, predict_verdict
from .evidence import EvidenceStore
from .media import prepare_media
from .output_schemas import ClaimNormalizationOutput, validate_output
from .retrieval import collect_evidence
from .runtime import QwenRuntime

DIMENSIONS = ("subject", "action", "time", "location", "attribution", "context")
NORMALIZE_PROMPT = """Extract assertions from the supplied claim. Output only JSON with exactly this shape:
{"claim_components":[{"text":"","subject":null,"action":null,"time":null,"location":null,"attribution":null,"context":null}]}

Use one or more components covering every assertion; text must be an exact
contiguous passage of the claim. Preserve language, negation, modality, quantifiers, uncertainty,
attribution and temporal/causal/conditional relations. Split only independently
meaningful clauses; keep collective actions and linked events together,
including their relation in text and action.

Include all six dimensions as nonempty exact copied phrases or null if unstated.
subject: actor/experiencer; action: asserted act/state with qualifications;
time: stated calendar date, clock time or period, never inferred capture time
or an event-only "when" link; location: stated physical event site, not objects;
attribution: named creator or publisher of the video, never a quoted speaker; context: stated framing/purpose, not event
relations. Do not paraphrase, add facts or resolve ambiguity. No extra keys,
Markdown or explanation.
"""


def validate_payload(payload, base_dir=None):
    claim = payload.get("claim")
    if not isinstance(claim, str) or not claim.strip():
        raise ValueError("claim must be a non-empty string")
    clean = {**payload, "claim": claim.strip()}
    metadata = payload.get("metadata", {})
    if metadata is None:
        metadata = {}
    clean["metadata"] = dict(metadata)
    transcript = payload.get("transcript")
    frames = payload.get("keyframes", [])
    if frames is None:
        frames = []
    base = Path(base_dir or Path.cwd())

    def media_path(value):
        path = Path(value)
        path = (base / path).resolve() if not path.is_absolute() else path.resolve()
        return str(path)

    clean["transcript"] = transcript.strip() if transcript else None
    clean["keyframes"] = [media_path(p) for p in frames]
    if payload.get("video_path") is not None:
        clean["video_path"] = media_path(payload["video_path"])
    return clean


def _normalize_claim(runtime, claim, errors):
    raw = runtime.generate(
        NORMALIZE_PROMPT, {"claim": claim}, max_new_tokens=2048, output_model=ClaimNormalizationOutput
    )
    components = validate_output(ClaimNormalizationOutput, raw)["claim_components"]
    normalized = " ".join(claim.split())
    folded = normalized.casefold()
    output = []
    for index, component in enumerate(components, 1):
        text = " ".join(component["text"].split())
        if text not in normalized:
            raise ValueError("Claim component text must be an exact passage from normalized_claim")
        row = {"id": "claim_" + str(index), "text": text}
        for dimension in DIMENSIONS:
            value = component[dimension]
            if value is not None:
                value = " ".join(value.split())
                # Letter case may differ, e.g. subject "the FBI" from a claim starting "The FBI".
                if value.casefold() not in folded:
                    # A paraphrased dimension is dropped; the component itself is still checked.
                    errors.append({
                        "stage": "normalize",
                        "component_id": row["id"],
                        "message": "Claim dimension " + dimension + " was not copied from the claim; set to null",
                    })
                    value = None
            row[dimension] = value
        output.append(row)
    return normalized, output


def _relations(results):
    relations, trace = [], []
    for result in results:
        for pillar, assessment in {
            "core": result["core_assessment"],
            **result["pillar_assessments"],
        }.items():
            for key, stance in (
                ("supporting_citations", "supports"),
                ("refuting_citations", "refutes"),
            ):
                for citation in assessment[key]:
                    relations.append(
                        {
                            "component_id": result["component_id"],
                            "pillar": pillar,
                            "stance": (
                                "unresolved" if assessment["status"] == "unknown" else stance
                            ),
                            **citation,
                        }
                    )
            trace.append(
                {
                    "component_id": result["component_id"],
                    "pillar": pillar,
                    "agent": assessment.get("agent"),
                    **(
                        {"reviewed_by": assessment["reviewed_by"]}
                        if "reviewed_by" in assessment else {}
                    ),
                    "status": assessment["status"],
                    "conclusion": assessment["explanation"],
                    "evidence_ids": list(
                        dict.fromkeys(
                            c["evidence_id"]
                            for key in ("supporting_citations", "refuting_citations")
                            for c in assessment[key]
                        )
                    ),
                }
            )
    return relations, trace


def verify_claim(
    payload: dict,
    *,
    work_dir: Path,
    model_cache: Path,
    runtime: QwenRuntime | None = None,
    evidence: dict | None = None,
    save_evidence: Path | None = None,
    save_pillars: Path | None = None,
    ablate=(),
) -> dict:
    payload = validate_payload(payload)
    work_dir = Path(work_dir).resolve()
    result = {
        "claim": payload["claim"],
        "normalized_claim": None,
        "claim_components": [],
        "component_results": [],
        "verdict": "NEI",
        "proposed_verdict": None,
        "explanation": "",
        "open_questions": [],
        "citations": [],
        "evidence": [],
        "evidence_relations": [],
        "trace": [],
        "status": "error",
        "errors": [],
    }
    errors = result["errors"]
    store = EvidenceStore()
    owns_runtime = runtime is None
    stage = "model"
    try:
        if runtime is None:
            runtime = QwenRuntime(Path(model_cache))
        runtime.last_evidence_ids = []
        runtime.load_text()
        if evidence is not None:
            stage = "evidence"
            if evidence.get("claim") != payload["claim"]:
                raise ValueError("Evidence snapshot belongs to a different claim")
            normalized = evidence["normalized_claim"]
            components = evidence["claim_components"]
            result.update(
                normalized_claim=normalized,
                claim_components=components,
                media=evidence["media"],
                evidence_model=evidence.get("model"),
            )
            media = {**evidence["media"], "analysis": evidence["media_analysis"]}
            store.restore(evidence["evidence"])
            errors.extend(evidence["errors"])
        else:
            result["evidence_model"] = runtime.model_name
            stage = "normalize"
            normalized, components = _normalize_claim(runtime, payload["claim"], errors)
            result.update(normalized_claim=normalized, claim_components=components)
            stage = "media"
            if (
                payload.get("keyframes")
                or payload.get("video_path")
                or payload.get("post_url")
            ):
                media = prepare_media(payload, work_dir)
            else:
                media = {
                    "frames": [],
                    "video_path": None,
                    "frame_timestamps": [],
                    "errors": [],
                }
            errors.extend(media["errors"])
            result["media"] = {
                "frames": [str(p) for p in media["frames"]],
                "video_path": media["video_path"],
                "frame_timestamps": media["frame_timestamps"],
            }
            try:
                media["analysis"] = runtime.analyze_frames(media["frames"])
                if media["frames"]:
                    observation = json.dumps(
                        {
                            k: v
                            for k, v in media["analysis"].items()
                            if k not in {"model", "frames", "status"}
                        },
                        ensure_ascii=False,
                    )
                    store.add(
                        "keyframe_analysis",
                        str(media["frames"][0]),
                        observation,
                        method="qwen_vision",
                        verified=False,
                        frames=[str(p) for p in media["frames"]],
                        frame_timestamps=media["frame_timestamps"],
                    )
            except ImportError:
                raise
            except Exception as error:
                errors.append({"stage": "vision", "message": str(error)[:500]})
                media["analysis"] = {}
            for kind, observation in (
                ("supplied_metadata", payload["metadata"]),
                ("supplied_transcript", payload.get("transcript")),
            ):
                if observation:
                    store.add(
                        kind,
                        "input:" + kind,
                        json.dumps(observation, ensure_ascii=False),
                        method="user_input",
                        verified=False,
                    )
            stage = "retrieval"
            collect_evidence(payload, components, media, store, errors)
            if save_evidence is not None:
                # Everything the pillar and verdict agents consume, so another model or
                # budget can later judge exactly the same evidence.
                write_json(
                    save_evidence,
                    {
                        "claim": payload["claim"],
                        "model": runtime.model_name,
                        "created_at": now(),
                        "normalized_claim": normalized,
                        "claim_components": components,
                        "media": result["media"],
                        "media_analysis": media["analysis"],
                        "evidence": store.items,
                        "errors": errors,
                    },
                )
        stage = "model"
        runtime.load_text()
        stage = "pillars"
        if evidence is not None and "component_results" in evidence:
            # A pillar snapshot: the pillar agents are not rerun, only the verdict agent.
            result["component_results"] = evidence["component_results"]
            result["pillar_model"] = evidence.get("pillar_model")
        else:
            reference = {
                "post_url": payload.get("post_url"),
                "frames": [str(p) for p in media["frames"]],
                "video_path": media["video_path"],
            }
            for component in components:
                result["component_results"].append(
                    analyze_component(component, store, runtime, errors, reference)
                )
            result["pillar_model"] = runtime.model_name
            if save_pillars is not None:
                # The evidence snapshot plus the pillar findings before the verdict review,
                # so pillars can be excluded later by rerunning the verdict agent alone.
                write_json(
                    save_pillars,
                    {
                        "claim": payload["claim"],
                        "model": result["evidence_model"],
                        "pillar_model": runtime.model_name,
                        "created_at": now(),
                        "normalized_claim": normalized,
                        "claim_components": components,
                        "media": result["media"],
                        "media_analysis": media["analysis"],
                        "evidence": store.items,
                        "errors": errors,
                        "component_results": result["component_results"],
                    },
                )
        for component_result in result["component_results"]:
            for pillar in ablate:
                # Same treatment as a dimension the claim does not assert: no review, no veto.
                component_result["pillar_assessments"][pillar] = {
                    **empty_assessment(False),
                    "explanation": "Pillar excluded from this run.",
                    "agent": pillar + "_agent",
                }
        stage = "verdict"
        result.update(
            predict_verdict(
                components, result["component_results"], store, runtime,
                errors=errors, payload=payload, media_analysis=media.get("analysis"),
            )
        )
        result["status"] = "partial" if errors else "ok"
    except (ImportError, StopRun):
        # A missing library or an exhausted API key stops the batch instead of failing
        # every record; --resume reruns the records left without a result.
        raise
    except Exception as error:
        errors.append({"stage": stage, "message": str(error)[:500]})
        result["explanation"] = (
            "Verification could not be completed because the " + stage + " step failed."
        )
    finally:
        if owns_runtime and runtime is not None:
            try:
                runtime.unload()
            except Exception as error:
                errors.append({"stage": "cleanup", "message": str(error)[:500]})
                result["status"] = "error"
        result["evidence"] = store.items
        result["evidence_relations"], result["trace"] = _relations(
            result["component_results"]
        )
    return result
