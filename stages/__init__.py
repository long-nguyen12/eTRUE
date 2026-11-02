MODELS = {
    "clip": "openai/clip-vit-base-patch32",
    "transcript": "small",
    "vision": "unsloth/Qwen3.5-4B",
    "text": "unsloth/Qwen3.5-4B",
    "location": "dslim/distilbert-NER",
}

PIPELINE_STAGES = (
    "bootstrap",
    "match",
    "vision",
    "web",
    "search",
    "text",
    "factcheck",
    "location",
    "geocode",
    "audit",
    "export",
)
