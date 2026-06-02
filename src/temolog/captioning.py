import json
from dataclasses import asdict
from pathlib import Path

from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor

from temolog.types import CaptionRecord

# ---------------------------------------------------------------------------
# Captioning pipeline
# ---------------------------------------------------------------------------
# 1. sample_video_frames()  → raw frame dicts
# 2. generate_captions()    → CaptionRecord list (expensive — runs BLIP)
# 3. save_captions()        → persist to JSON to avoid re-running BLIP
# 4. load_cached_captions() → reload from JSON for downstream modules
# ---------------------------------------------------------------------------


def load_cached_captions(cache_path: Path) -> list[CaptionRecord]:
    """Reload previously generated captions from a JSON cache file.

    If the cache file doesn't exist (first run) simply returns an empty list.
    """
    if not cache_path.exists():
        return []
    payload = json.loads(cache_path.read_text())
    return [CaptionRecord(**item) for item in payload]


def save_captions(cache_path: Path, captions: list[CaptionRecord]) -> None:
    """Persist a list of CaptionRecord objects to a JSON cache file."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps([asdict(item) for item in captions], indent=2))


def generate_captions(video_id: str, frames: list[dict[str, object]]) -> list[CaptionRecord]:
    """Run BLIP image captioning on each sampled frame.

    For every frame dict (from ``sample_video_frames()``):
        1. Convert BGR numpy array → RGB PIL Image.
        2. Encode with BLIP processor.
        3. Generate up to 30 tokens with the BLIP model.
        4. Decode the output tokens into an English caption.
        5. Wrap everything in a ``CaptionRecord``.

    Returns a list with one CaptionRecord per input frame, preserving the
    original frame_index and time_sec from sampling.

    Note: this function downloads the BLIP model on first call (~1 GB) and
    runs on CPU by default.
    """
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    captions: list[CaptionRecord] = []

    for frame_info in frames:
        image = Image.fromarray(frame_info["frame"][:, :, ::-1])
        inputs = processor(images=image, return_tensors="pt")
        output = model.generate(**inputs, max_new_tokens=30)
        text = processor.decode(output[0], skip_special_tokens=True)
        captions.append(
            CaptionRecord(
                video_id=video_id,
                frame_index=int(frame_info["frame_index"]),
                time_sec=float(frame_info["time_sec"]),
                text=text,
            )
        )

    return captions
