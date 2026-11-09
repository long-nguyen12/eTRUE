
MODELS = {
    "clip": "openai/clip-vit-base-patch32",
    "transcript": "small",
    "vision": "Qwen/Qwen3.5-2B",
    "text": "Qwen/Qwen3.5-2B",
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
