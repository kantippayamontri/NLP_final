import json
from dataclasses import asdict
from pathlib import Path

from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor

from temolog.types import CaptionRecord


def load_cached_captions(cache_path: Path) -> list[CaptionRecord]:
    if not cache_path.exists():
        return []
    payload = json.loads(cache_path.read_text())
    return [CaptionRecord(**item) for item in payload]


def save_captions(cache_path: Path, captions: list[CaptionRecord]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps([asdict(item) for item in captions], indent=2))


def generate_captions(video_id: str, frames: list[dict[str, object]]) -> list[CaptionRecord]:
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
