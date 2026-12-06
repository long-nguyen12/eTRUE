import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, RootModel, StringConstraints, ValidationError

NonemptyString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
VerdictLabel = Literal["TRUE", "FALSE"]
FineLabel = Literal[
    "True", "Mostly True", "Correct Attribution", "False", "Miscaptioned", "Mixture", "Fake", "Mostly False"
]
Confidence = Annotated[int, Field(ge=50, le=100)]


class OutputModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class JsonObject(RootModel[dict[str, JsonValue]]):
    model_config = ConfigDict(strict=True)


class ClaimComponent(OutputModel):
    text: NonemptyString
    subject: NonemptyString | None
    action: NonemptyString | None
    time: NonemptyString | None
    location: NonemptyString | None
    attribution: NonemptyString | None
    context: NonemptyString | None


class ClaimNormalizationOutput(OutputModel):
    claim_components: Annotated[list[ClaimComponent], Field(min_length=1)]


class VisionOutput(OutputModel):
    scene_summary: str
    ocr_text: list[str]
    landmarks: list[str]
    signs_and_logos: list[str]
    languages: list[str]
    terrain_and_weather: list[str]
    candidate_locations: list[str]


class Citation(OutputModel):
    evidence_id: NonemptyString
    quote: NonemptyString


class Assessment(OutputModel):
    status: Literal["supported", "refuted", "unknown"]
    explanation: str
    supporting_citations: list[Citation]
    refuting_citations: list[Citation]


class ComponentAssessment(Assessment):
    component_id: NonemptyString


class ProvenanceAssessment(ComponentAssessment):
    provenance_required: bool


class AgentOutput(OutputModel):
    assessments: Annotated[list[ComponentAssessment], Field(min_length=1)]


class ProvenanceAgentOutput(OutputModel):
    assessments: Annotated[list[ProvenanceAssessment], Field(min_length=1)]


class ComponentVerdict(OutputModel):
    component_id: NonemptyString
    explanation: str
    verdict: VerdictLabel
    confidence: Confidence


class VerdictOutput(OutputModel):
    verdict: VerdictLabel
    fine_label: FineLabel
    confidence: Confidence
    explanation: str
    pillar_explanations: dict[str, str]
    component_verdicts: Annotated[list[ComponentVerdict], Field(min_length=1)]


def _object(properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def _per_component(entries):
    return {"type": "array", "prefixItems": entries, "minItems": len(entries), "maxItems": len(entries)}


def agent_request_schema(component_ids: list[str], citable: list[str], provenance=False) -> dict:
    assessment = Assessment.model_json_schema()["properties"]
    if citable:
        citation = _object({
            "evidence_id": {"enum": list(citable)},
            "quote": {"type": "string", "minLength": 1, "maxLength": 500},
        })
        citations = {"type": "array", "items": citation, "maxItems": 4}
    else:
        citations = {"type": "array", "maxItems": 0}
    entries = [
        _object({
            "component_id": {"const": component_id},
            "supporting_citations": citations,
            "refuting_citations": citations,
            "explanation": {**assessment["explanation"], "maxLength": 400},
            **({"provenance_required": {"type": "boolean"}} if provenance else {}),
            "status": assessment["status"],
        })
        for component_id in component_ids
    ]
    return _object({"assessments": _per_component(entries)})


def verdict_request_schema(component_ids: list[str], pillars: list[str], fine_labels: dict) -> dict:
    schema = VerdictOutput.model_json_schema()
    component, top = schema["$defs"]["ComponentVerdict"]["properties"], schema["properties"]
    explanation = {**top["explanation"], "maxLength": 400}
    entries = [
        _object({
            "component_id": {"const": component_id},
            "explanation": {**component["explanation"], "maxLength": 400},
            "verdict": component["verdict"],
            "confidence": component["confidence"],
        })
        for component_id in component_ids
    ]
    shared = {
        "component_verdicts": _per_component(entries),
        "pillar_explanations": _object({pillar: explanation for pillar in pillars}),
        "explanation": explanation,
    }
    return {"anyOf": [
        _object({
            **shared,
            "verdict": {"const": verdict},
            "fine_label": {"enum": list(labels)},
            "confidence": top["confidence"],
        })
        for verdict, labels in fine_labels.items()
    ]}


def vision_request_schema() -> dict:
    items = {"type": "array", "items": {"type": "string", "maxLength": 300}, "maxItems": 3}
    return _object({
        name: {"type": "string", "maxLength": 500} if name == "scene_summary" else items
        for name in VisionOutput.model_fields
    })


def _validation_message(model, error):
    errors = error.errors(include_input=False, include_url=False)
    details = []
    for item in errors[:3]:
        path = ".".join(map(str, item["loc"])) or "$"
        details.append(path + ": " + item["msg"])
    if len(errors) > 3:
        details.append(str(len(errors) - 3) + " more validation errors")
    return model.__name__ + ": " + "; ".join(details)


def validate_output(model: type[BaseModel], value: dict) -> dict:
    try:
        value = JsonObject.model_validate(value).root
        _check_finite_numbers(value)
        return model.model_validate(value).model_dump(mode="json")
    except ValidationError as error:
        raise ValueError(_validation_message(model, error)) from None


def parse_json_object(text: str) -> dict:
    try:
        value = JsonObject.model_validate_json(text).root
        _check_finite_numbers(value)
        return value
    except ValidationError as error:
        raise ValueError(_validation_message(JsonObject, error)) from None


def _check_finite_numbers(value):
    try:
        json.dumps(value, allow_nan=False)
    except ValueError:
        raise ValueError("Model output contains a non-finite JSON number") from None
