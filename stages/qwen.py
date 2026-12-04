import inspect
import logging

from stages import MODELS
from utils.llm_server import chat, check_server, complete, served_model_id, server_url
from utils.model_output import device_and_dtype, free_model_memory

log = logging.getLogger("etrue")

# Bounds image tokens per frame, matching pipeline/runtime.py.
MAX_PIXELS = 1280 * 28 * 28
# Smallest llama-server context: text requests take up to 12288 + 512 tokens, and the server
# decides how many tokens the four keyframes of a vision request take.
MIN_CONTEXT = 16384

_models = {}


def _chat_template(owner, messages, **kwargs):
    try:
        return owner.apply_chat_template(
            messages, add_generation_prompt=True, enable_thinking=False, **kwargs
        )
    except TypeError:
        return owner.apply_chat_template(messages, add_generation_prompt=True, **kwargs)


class QwenModel:
    def __init__(self, model_id):
        self.model_id = model_id
        self.url = server_url()
        if self.url:
            from transformers import AutoTokenizer

            # Only the tokenizer is loaded; llama-server holds the weights.
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
            self.server = check_server(self.url, self.tokenizer, MIN_CONTEXT)
            log.info("using llama-server %s with the %s tokenizer", self.server, model_id)
            return

        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        self.torch = torch
        self.device, dtype = device_and_dtype()
        log.info("loading %s on %s", model_id, self.device)
        self.processor = AutoProcessor.from_pretrained(model_id, max_pixels=MAX_PIXELS)
        self.tokenizer = self.processor.tokenizer
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForMultimodalLM.from_pretrained(model_id, dtype=dtype).to(self.device)
        self.model.eval()

    def text_prompt(self, system, user):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        return _chat_template(self.tokenizer, messages, tokenize=False)

    def count_tokens(self, prompt):
        return len(self.tokenizer(prompt, truncation=False)["input_ids"])

    def _generate(self, inputs, max_new_tokens):
        inputs = inputs.to(self.device)
        with self.torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        width = inputs["input_ids"].shape[-1]
        return [self.tokenizer.decode(row[width:], skip_special_tokens=True) for row in output_ids]

    def generate_text(self, prompts, max_new_tokens):
        if not prompts:
            return []
        if self.url:
            return [
                complete(self.url, self.tokenizer(prompt, truncation=False)["input_ids"], max_new_tokens)[0]
                for prompt in prompts
            ]
        inputs = self.tokenizer(list(prompts), return_tensors="pt", padding=True, truncation=False)
        return self._generate(inputs, max_new_tokens)

    def generate_vision(self, conversations, max_new_tokens, json_schema=None):
        if not conversations:
            return []
        if self.url:
            return [chat(self.url, conversation, max_new_tokens, json_schema)[0] for conversation in conversations]
        # The transformers path has no grammar: json_schema is not applied.
        # Newer transformers take processor options in processor_kwargs; older ones take them directly.
        parameters = inspect.signature(self.processor.apply_chat_template).parameters
        padding = {"processor_kwargs": {"padding": True}} if "processor_kwargs" in parameters else {"padding": True}
        inputs = _chat_template(
            self.processor,
            list(conversations),
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            **padding,
        )
        return self._generate(inputs, max_new_tokens)


def shared_qwen(model_id=None):
    model_id = model_id or MODELS["text"]
    if model_id not in _models:
        _models[model_id] = QwenModel(model_id)
    return _models[model_id]


def use_served_model():
    # As in the verifier, a llama-server run uses the served model's tokenizer and chat template,
    # and the sidecars name that model. Checks the server and returns its GGUF file.
    MODELS["vision"] = MODELS["text"] = served_model_id(server_url())
    return shared_qwen().server


def release_qwen():
    _models.clear()
    free_model_memory()
