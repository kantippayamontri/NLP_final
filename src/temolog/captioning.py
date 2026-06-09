import json
from dataclasses import asdict
from pathlib import Path

from PIL import Image
from transformers import (
    AutoProcessor,
    BlipForConditionalGeneration,
    BlipProcessor,
    Florence2ForConditionalGeneration,
)

from temolog.types import CaptionRecord

_CAPTION_PREFIXES = (
    "The image shows ",
    "This image shows ",
    "The image depicts ",
    "This image depicts ",
    "In this image, ",
    "In the image, ",
)


def clean_caption_text(text: str) -> str:
    for prefix in _CAPTION_PREFIXES:
        if text.startswith(prefix):
            return text[len(prefix):]
    return text


def load_cached_captions(cache_path: Path) -> list[CaptionRecord]:
    if not cache_path.exists():
        return []
    payload = json.loads(cache_path.read_text())
    records = []
    for item in payload:
        if "model" not in item:
            item["model"] = "blip"
        item["text"] = clean_caption_text(item["text"])
        records.append(CaptionRecord(**item))
    return records


def save_captions(cache_path: Path, captions: list[CaptionRecord]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps([asdict(item) for item in captions], indent=2))


# ---------------------------------------------------------------------------
# Model loading (lazy — loaded once per process)
# ---------------------------------------------------------------------------

_blip_processor: BlipProcessor | None = None
_blip_model: BlipForConditionalGeneration | None = None


def _load_blip() -> tuple[BlipProcessor, BlipForConditionalGeneration]:
    global _blip_processor, _blip_model
    if _blip_processor is None:
        _blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        _blip_model = BlipForConditionalGeneration.from_pretrained(
            "Salesforce/blip-image-captioning-base", device_map="auto"
        )
    return _blip_processor, _blip_model


_florence2_processor: AutoProcessor | None = None
_florence2_model: Florence2ForConditionalGeneration | None = None


def _load_florence2():
    global _florence2_processor, _florence2_model
    if _florence2_processor is None:
        model_id = "florence-community/Florence-2-base"
        _florence2_processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        _florence2_model = Florence2ForConditionalGeneration.from_pretrained(
            model_id, trust_remote_code=True, device_map="auto"
        )
    return _florence2_processor, _florence2_model


# ---------------------------------------------------------------------------
# Caption generation (per-frame)
# ---------------------------------------------------------------------------

TASK_PROMPT = "<MORE_DETAILED_CAPTION>" # for detailed description


def _generate_blip(
    processor: BlipProcessor,
    model: BlipForConditionalGeneration,
    image: Image.Image,
) -> str:
    inputs = processor(images=image, return_tensors="pt").to(model.device)
    output = model.generate(**inputs, max_new_tokens=100)
    return processor.decode(output[0], skip_special_tokens=True)


def _generate_florence2(
    processor,
    model: Florence2ForConditionalGeneration,
    image: Image.Image,
) -> str:
    inputs = processor(text=TASK_PROMPT, images=image, return_tensors="pt").to(model.device)
    generated_ids = model.generate(**inputs, max_new_tokens=100, num_beams=3)
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
    parsed = processor.post_process_generation(
        generated_text, task=TASK_PROMPT, image_size=image.size
    )
    return parsed[TASK_PROMPT]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def generate_captions(
    video_id: str,
    frames: list[dict[str, object]],
    *,
    model: str = "florence2",
) -> list[CaptionRecord]:
    if model == "blip":
        processor, _model = _load_blip()
        generate_fn = _generate_blip
    elif model == "florence2":
        processor, _model = _load_florence2()
        generate_fn = _generate_florence2
    else:
        raise ValueError(f"Unknown captioning model: {model!r}. Use 'blip' or 'florence2'.")

    captions: list[CaptionRecord] = []

    for frame_info in frames:
        image = Image.fromarray(frame_info["frame"][:, :, ::-1])
        text = clean_caption_text(generate_fn(processor, _model, image))
        captions.append(
            CaptionRecord(
                video_id=video_id,
                frame_index=int(frame_info["frame_index"]),
                time_sec=float(frame_info["time_sec"]),
                text=text,
                model=model,
            )
        )

    return captions
