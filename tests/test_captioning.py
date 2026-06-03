import json
from pathlib import Path

from temolog.captioning import load_cached_captions, save_captions
from temolog.types import CaptionRecord


def test_caption_cache_round_trip(tmp_path: Path):
    cache_path = tmp_path / "demo.json"
    captions = [CaptionRecord(video_id="demo", frame_index=0, time_sec=0.0, text="a man holds a bag", model="blip")]

    save_captions(cache_path, captions)
    restored = load_cached_captions(cache_path)

    assert restored[0].text == "a man holds a bag"
    assert json.loads(cache_path.read_text())[0]["video_id"] == "demo"
