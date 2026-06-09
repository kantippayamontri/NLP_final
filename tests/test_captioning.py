import json
from pathlib import Path

from temolog.captioning import clean_caption_text, load_cached_captions, save_captions
from temolog.types import CaptionRecord


def test_clean_caption_text_removes_leading_image_boilerplate():
    assert clean_caption_text("The image shows a man holding a cup.") == "a man holding a cup."
    assert clean_caption_text("This image shows a woman walking.") == "a woman walking."
    assert clean_caption_text("The image depicts a person sitting.") == "a person sitting."
    assert clean_caption_text("This image depicts a room with a table.") == "a room with a table."
    assert clean_caption_text("In this image, a man is standing.") == "a man is standing."
    assert clean_caption_text("In the image, a woman is reading.") == "a woman is reading."


def test_clean_caption_text_preserves_non_boilerplate_text():
    assert clean_caption_text("A man is holding a cup.") == "A man is holding a cup."
    assert clean_caption_text("The man shows a cup to another person.") == "The man shows a cup to another person."


def test_caption_cache_round_trip(tmp_path: Path):
    cache_path = tmp_path / "demo.json"
    captions = [CaptionRecord(video_id="demo", frame_index=0, time_sec=0.0, text="a man holds a bag", model="blip")]

    save_captions(cache_path, captions)
    restored = load_cached_captions(cache_path)

    assert restored[0].text == "a man holds a bag"
    assert json.loads(cache_path.read_text())[0]["video_id"] == "demo"


def test_load_cached_captions_cleans_boilerplate(tmp_path: Path):
    cache_path = tmp_path / "demo.json"
    cache_path.write_text(json.dumps([
        {
            "video_id": "demo",
            "frame_index": 0,
            "time_sec": 0.0,
            "text": "The image shows a man holding a bag.",
            "model": "florence2",
        }
    ]))

    restored = load_cached_captions(cache_path)

    assert restored[0].text == "a man holding a bag."
