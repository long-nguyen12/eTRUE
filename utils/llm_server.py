# Client for a local llama.cpp server (llama-server), enabled by ETRUE_LLM_URL. Text prompts are
# rendered and tokenized with the Hugging Face tokenizer of the same model and sent as token IDs,
# so the model sees the same prompt as on the transformers path.
import base64
import io
import os
import re

import requests

from utils.errors import StopRun

TIMEOUT = 600
# Greedy, as on the transformers path. The prompt cache is off because llama.cpp warns that it
# can make results nondeterministic.
GREEDY = {"temperature": 0, "top_k": 1, "seed": 0, "repeat_penalty": 1.0, "cache_prompt": False}
# Hugging Face organisation of each model family whose GGUF names are recognised.
FAMILY_ORGS = {"gemma": "google", "qwen": "Qwen"}
# A short conversation whose rendered prompt must match the server's chat template.
TEMPLATE_PROBE = [{"role": "system", "content": "Return JSON."}, {"role": "user", "content": "Hi"}]


def server_url():
    return os.environ.get("ETRUE_LLM_URL", "").strip().rstrip("/") or None


def _call(url, path, payload=None):
    try:
        if payload is None:
            response = requests.get(url + path, timeout=30)
        else:
            response = requests.post(url + path, json=payload, timeout=TIMEOUT)
    except requests.RequestException as error:
        raise StopRun(f"llama-server at {url} is unreachable: {error}") from None
    if response.status_code != 200:
        raise RuntimeError(f"llama-server {path} returned {response.status_code}: {response.text[:300]}")
    return response.json()


def complete(url, token_ids, max_new_tokens, json_schema=None):
    payload = {"prompt": list(token_ids), "n_predict": max_new_tokens, **GREEDY}
    if json_schema is not None:
        # Grammar-constrained sampling: small quantized models otherwise break long JSON objects.
        payload["json_schema"] = json_schema
    data = _call(url, "/completion", payload)
    return data["content"], data.get("tokens_predicted", 0)


def chat(url, messages, max_new_tokens, json_schema=None):
    # Images arrive as PIL images in the transformers message format.
    converted = [
        {
            "role": message["role"],
            "content": (
                [_content_part(part) for part in message["content"]]
                if isinstance(message["content"], list)
                else message["content"]
            ),
        }
        for message in messages
    ]
    payload = {
        "messages": converted,
        "max_tokens": max_new_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
        **GREEDY,
    }
    if json_schema is not None:
        payload["json_schema"] = json_schema
    data = _call(url, "/v1/chat/completions", payload)
    return data["choices"][0]["message"]["content"], (data.get("usage") or {}).get("completion_tokens", 0)


def _content_part(part):
    if part.get("type") != "image":
        return part
    buffer = io.BytesIO()
    # PNG is lossless at any level; level 1 is several times faster than the default 6.
    part["image"].save(buffer, format="PNG", compress_level=1)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}}


def served_model_id(url):
    # Hugging Face ID of the served model, from its -hf alias or GGUF file name, e.g.
    # unsloth/gemma-4-26B-A4B-it-GGUF:Q8_0 or gemma-4-26B-A4B-it-Q8_0.gguf -> google/gemma-4-26B-A4B-it.
    props = _call(url, "/props")
    name = re.split(r"[\\/]", props.get("model_alias") or props.get("model_path") or "")[-1].split(":")[0]
    name = re.sub(r"-GGUF$", "", name, flags=re.I)
    name = re.sub(r"(?:-UD)?-(?:I?Q\d\w*|BF16|F16|F32)(?:\.gguf)?$|\.gguf$", "", name, flags=re.I)
    org = next((org for family, org in FAMILY_ORGS.items() if name.lower().startswith(family)), None)
    if org is None:
        raise StopRun(f"Cannot tell the Hugging Face model of llama-server's {name!r}; pass --model")
    return org + "/" + name


def server_has_vision(url):
    # False when llama-server runs without an mmproj file.
    return (_call(url, "/props").get("modalities") or {}).get("vision", True)


def check_server(url, tokenizer, min_context=None):
    # Token IDs are only meaningful if the served model uses this tokenizer.
    sample = "Video fact-check, 2026-11-26: Hà Nội, São Paulo, Москва."
    expected = tokenizer(sample, add_special_tokens=False)["input_ids"]
    served = _call(url, "/tokenize", {"content": sample, "add_special": False})["tokens"]
    if served != expected:
        raise StopRun(f"llama-server at {url} does not serve a model with the {tokenizer.name_or_path} tokenizer")
    props = _call(url, "/props")
    # Models of one family share a vocabulary but not always a chat template: Gemma 4 26B-A4B
    # opens an empty thought channel that the E2B template lacks, and without it the 26B loops.
    try:
        served_prompt = _call(
            url, "/apply-template",
            {"messages": TEMPLATE_PROBE, "chat_template_kwargs": {"enable_thinking": False}},
        )["prompt"]
    except RuntimeError:
        served_prompt = None  # a build without /apply-template: only the tokenizer check applies
    prompt = tokenizer.apply_chat_template(
        TEMPLATE_PROBE, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    if served_prompt is not None and prompt.removeprefix(tokenizer.bos_token or "") != served_prompt:
        raise StopRun(
            f"The chat template of {tokenizer.name_or_path} differs from that of the served model "
            f"({props.get('model_alias') or props.get('model_path')}): prompts end with {prompt[-40:]!r} "
            f"here and {served_prompt[-40:]!r} on the server. Leave out --model, or pass the served "
            "model's Hugging Face ID."
        )
    context = (props.get("default_generation_settings") or {}).get("n_ctx")
    if min_context and context and context < min_context:
        raise StopRun(f"llama-server context is {context} tokens; start it with -c {min_context} or more")
    return props.get("model_path") or url
