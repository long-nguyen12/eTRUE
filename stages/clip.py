import logging

from stages import MODELS
from utils.model_output import device_and_dtype, free_model_memory
from utils.records import frame_paths

log = logging.getLogger("etrue")


def image_dhash(image):
    """64-bit difference hash of a PIL image."""
    from PIL import Image

    pixels = list(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).getdata())
    value = 0
    for row in range(8):
        for column in range(8):
            value = (value << 1) | (pixels[row * 9 + column] > pixels[row * 9 + column + 1])
    return value


def embed_keyframes(records, source):
    """Return {claim_id: {"embeddings", "frames", "hashes"}} for records with keyframes."""
    import torch
    from PIL import Image
    from transformers import AutoProcessor, CLIPModel

    device, dtype = device_and_dtype()
    processor = AutoProcessor.from_pretrained(MODELS["clip"])
    model = CLIPModel.from_pretrained(MODELS["clip"], dtype=dtype).to(device)
    model.eval()
    results = {}

    for number, record in enumerate(records, 1):
        frames = frame_paths(source, record)
        if not frames:
            continue
        images = []
        for frame in frames:
            with Image.open(frame) as image:
                images.append(image.convert("RGB"))
        inputs = processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device=device, dtype=dtype)
        with torch.inference_mode():
            features = model.get_image_features(pixel_values=pixel_values)
            features = features.pooler_output if hasattr(features, "pooler_output") else features
            epsilon = torch.finfo(features.dtype).eps
            features = features / features.norm(p=2, dim=-1, keepdim=True).clamp_min(epsilon)
        results[record["claim_id"]] = {
            "embeddings": features.float().cpu().numpy(),
            "frames": [frame.name for frame in frames],
            "hashes": [image_dhash(image) for image in images],
        }
        if number % 25 == 0:
            log.info("clip %d/%d", number, len(records))
    model = processor = None
    free_model_memory()
    return results
