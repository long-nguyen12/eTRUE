
MODELS = {
    "clip": "openai/clip-vit-base-patch32",
    "transcript": "small",
    "vision": "google/gemma-4-E2B-it",
    "text": "google/gemma-4-E2B-it",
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
