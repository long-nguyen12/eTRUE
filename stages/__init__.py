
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
# Stages of "etrue_enrich.py all". factcheck made 26% of the LLM calls of eTRUE_v3 and added 7
# fields to 5 of its 2510 records; it still runs on its own, and on the website. match finds copies
# only among TRUE records: in eTRUE_v3, 79 of its 125 pairs were the same post and 11 records
# took "earlier version found" from it, several from unrelated videos. Records added on the
# website and the verifier never use it, so provenance rests on web, archive and image search.
# It still runs on its own, e.g. to find videos shared by train_val and test.
ALL_STAGES = tuple(stage for stage in PIPELINE_STAGES if stage not in {"match", "factcheck"})
