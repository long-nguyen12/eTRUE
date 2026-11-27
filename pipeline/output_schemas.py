import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, RootModel, StringConstraints, ValidationError

NonemptyString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
# Two mandatory labels, as in the TRUE paper's 3MFact Reasoner.
VerdictLabel = Literal["TRUE", "FALSE"]
AssessmentName = Literal["core", "provenance", "source", "date", "location", "motivation"]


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


class ComponentVerdict(OutputModel):
    component_id: NonemptyString
    verdict: VerdictLabel
    explanation: str
    provenance_required: bool = True
    assessments: dict[AssessmentName, Assessment]


class VerdictOutput(OutputModel):
    verdict: VerdictLabel
    explanation: str
    open_questions: list[str]
    component_verdicts: Annotated[list[ComponentVerdict], Field(min_length=1)]


def verdict_request_schema(required: dict[str, list[str]], citable: dict[str, list[str]]) -> dict:
    # Unlike VerdictOutput, this fixes for constrained decoding each component ID, its assessment
    # keys and the evidence IDs each assessment may cite, ordered like the response template so
    # every label follows its assessments.
    schema = VerdictOutput.model_json_schema()
    defs, top = schema["$defs"], schema["properties"]
    component, assessment = defs["ComponentVerdict"]["properties"], defs["Assessment"]["properties"]

    def citations(ids):
        if not ids:
            return {"type": "array", "maxItems": 0}
        citation = {
            "type": "object",
            "properties": {"evidence_id": {"enum": list(ids)}, "quote": {"type": "string", "minLength": 1}},
            "required": ["evidence_id", "quote"],
            "additionalProperties": False,
        }
        return {"type": "array", "items": citation}

    def assessment_schema(name):
        lists = citations(citable.get(name, []))
        properties = {
            "status": assessment["status"],
            "explanation": assessment["explanation"],
            "supporting_citations": lists,
            "refuting_citations": lists,
        }
        return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}

    entries = []
    for component_id, names in required.items():
        properties = {
            "component_id": {"const": component_id},
            "assessments": {
                "type": "object",
                "properties": {name: assessment_schema(name) for name in names},
                "required": list(names),
                "additionalProperties": False,
            },
            "provenance_required": {"type": "boolean"},
            "explanation": component["explanation"],
            "verdict": component["verdict"],
        }
        entries.append({
            "type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False,
        })
    properties = {
        # llama.cpp reads prefixItems as a fixed-length tuple, one entry per component.
        "component_verdicts": {
            "type": "array", "prefixItems": entries,
            "minItems": len(entries), "maxItems": len(entries),
        },
        "explanation": top["explanation"],
        "verdict": top["verdict"],
        "open_questions": top["open_questions"],
    }
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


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
    # Pydantic's JSON parser accepts NaN/Infinity; JSON output must not contain them.
    try:
        json.dumps(value, allow_nan=False)
    except ValueError:
        raise ValueError("Model output contains a non-finite JSON number") from None
