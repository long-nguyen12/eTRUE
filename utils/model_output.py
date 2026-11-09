
import ast
import gc
import json
import sys


def escape_json_control_characters(text):
    cleaned = []
    inside_string = False
    escaped = False

    for character in text:
        if inside_string and ord(character) < 32:
            cleaned.append(json.dumps(character)[1:-1])
        else:
            cleaned.append(character)

        if escaped:
            escaped = False
        elif inside_string and character == "\\":
            escaped = True
        elif character == '"':
            inside_string = not inside_string

    return "".join(cleaned)


def parse_json_output(text):
    text = str(text or "").strip()
    if "```" in text:
        parts = text.split("```")
        text = max(parts, key=lambda part: part.count("{") + part.count("["))
        if text.lstrip().startswith("json"):
            text = text.lstrip()[4:].lstrip()

    starts = [index for index in (text.find("{"), text.find("[")) if index >= 0]
    if not starts:
        raise ValueError("Model output did not contain structured data")
    start = min(starts)
    closing = "}" if text[start] == "{" else "]"
    end = text.rfind(closing)
    if end < start:
        raise ValueError("Model output did not close its structured data")

    candidate = text[start : end + 1]
    decoder = json.JSONDecoder()
    try:
        return json.loads(candidate)
    except json.JSONDecodeError as json_error:
        try:
            obj, _ = decoder.raw_decode(candidate)
            return obj
        except json.JSONDecodeError:
            pass

        try:
            cleaned = escape_json_control_characters(candidate)
            try:
                return json.loads(cleaned)
            except json.JSONDecodeError:
                obj, _ = decoder.raw_decode(cleaned)
                return obj
        except json.JSONDecodeError:
            pass

        try:
            return ast.literal_eval(candidate)
        except (ValueError, SyntaxError) as error:
            raise ValueError(
                "Model output contained invalid structured data: " + json_error.msg
                + " (line " + str(json_error.lineno)
                + ", column " + str(json_error.colno) + ")"
            ) from error


def enum_value(value, allowed):
    if value is None:
        return None
    normalized = str(value).strip().lower()
    return normalized if normalized in allowed else None


def device_and_dtype():
    """Use FP16 on CUDA and FP32 on CPU, as every stage model did before."""
    import torch

    if torch.cuda.is_available():
        return "cuda", torch.float16
    return "cpu", torch.float32


def free_model_memory():
    """Collect released models; callers must drop their own references first."""
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
