import json
import tempfile
from pathlib import Path

import pytest


def _write_temp_cache(cache_dir: Path) -> Path:
    """Create a minimal demo cache structure for testing."""
    cache_dir.mkdir(parents=True, exist_ok=True)

    videos = [{"id": "TEST01", "video_url": "/media/TEST01.mp4", "caption_count": 10, "duration": 30.0, "caption_model": "florence2"}]
    (cache_dir / "videos.json").write_text(json.dumps(videos))

    timelines_dir = cache_dir / "timelines"
    timelines_dir.mkdir(parents=True, exist_ok=True)
    timeline = {
        "video_id": "TEST01",
        "video_url": "/media/TEST01.mp4",
        "duration": 30.0,
        "actions": [
            {
                "id": "walk-000-0.0",
                "name": "walk",
                "activity_type": "walk",
                "predicate": "walk",
                "args": {},
                "start": 0.0,
                "end": 5.0,
                "confidence": 0.9,
                "evidence": ["Raw: walk(), 0.0-2.0s"],
                "raw_event_count": 2,
                "verified": False,
                "parser_confidence": 0.7,
                "recheck_status": "verified",
                "recheck_confidence": 0.8,
                "recheck_reason": "standard confidence",
            }
        ],
    }
    (timelines_dir / "TEST01.json").write_text(json.dumps(timeline))

    explanations_dir = cache_dir / "explanations" / "TEST01"
    explanations_dir.mkdir(parents=True, exist_ok=True)
    explanation = {
        "action_id": "walk-000-0.0",
        "activity_type": "walk",
        "time_range": "0.0-5.0s",
        "summary": "A person is walking.",
        "confidence": 0.85,
        "source": "text_llm",
        "frame_times": [],
        "evidence": [],
        "explanation": "Parser evidence supports walking action.",
        "visual_details": [],
        "action_support": "verified",
        "fallback_reason": "",
    }
    (explanations_dir / "walk-000-0.0.json").write_text(json.dumps(explanation))

    return cache_dir


class TestDemoCache:
    def test_list_cached_videos(self, monkeypatch):
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = _write_temp_cache(Path(tmp) / "demo_cache")
            monkeypatch.setattr("backend.app.demo_cache.DEMO_CACHE_DIR", cache_dir)
            from backend.app.demo_cache import list_cached_videos

            videos = list_cached_videos()
            assert len(videos) == 1
            assert videos[0].id == "TEST01"
            assert videos[0].caption_count == 10

    def test_get_cached_timeline(self, monkeypatch):
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = _write_temp_cache(Path(tmp) / "demo_cache")
            monkeypatch.setattr("backend.app.demo_cache.DEMO_CACHE_DIR", cache_dir)
            from backend.app.demo_cache import get_cached_timeline

            timeline = get_cached_timeline("TEST01")
            assert timeline.video_id == "TEST01"
            assert len(timeline.actions) == 1
            assert timeline.actions[0].activity_type == "walk"

    def test_get_cached_timeline_unknown_video(self, monkeypatch):
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = _write_temp_cache(Path(tmp) / "demo_cache")
            monkeypatch.setattr("backend.app.demo_cache.DEMO_CACHE_DIR", cache_dir)
            from backend.app.demo_cache import get_cached_timeline

            with pytest.raises(FileNotFoundError):
                get_cached_timeline("NONEXISTENT")

    def test_get_cached_action_explanation(self, monkeypatch):
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = _write_temp_cache(Path(tmp) / "demo_cache")
            monkeypatch.setattr("backend.app.demo_cache.DEMO_CACHE_DIR", cache_dir)
            from backend.app.demo_cache import get_cached_action_explanation

            explanation = get_cached_action_explanation("TEST01", "walk-000-0.0")
            assert explanation.action_id == "walk-000-0.0"
            assert explanation.activity_type == "walk"
            assert explanation.confidence == 0.85

    def test_get_cached_action_explanation_unknown_action(self, monkeypatch):
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = _write_temp_cache(Path(tmp) / "demo_cache")
            monkeypatch.setattr("backend.app.demo_cache.DEMO_CACHE_DIR", cache_dir)
            from backend.app.demo_cache import get_cached_action_explanation

            with pytest.raises(FileNotFoundError):
                get_cached_action_explanation("TEST01", "nonexistent-action")

    def test_cached_video_exists(self, monkeypatch):
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = _write_temp_cache(Path(tmp) / "demo_cache")
            monkeypatch.setattr("backend.app.demo_cache.DEMO_CACHE_DIR", cache_dir)
            from backend.app.demo_cache import cached_video_exists

            assert cached_video_exists("TEST01") is True
            assert cached_video_exists("NONEXISTENT") is False

    def test_missing_cache_raises(self, monkeypatch):
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "nonexistent_demo_cache"
            monkeypatch.setattr("backend.app.demo_cache.DEMO_CACHE_DIR", cache_dir)
            from backend.app.demo_cache import CacheMissingError, list_cached_videos

            with pytest.raises(CacheMissingError, match="Demo cache missing"):
                list_cached_videos()
