import json
from pathlib import Path

from backend.app.config import TEST_PROJECT_DIR
from backend.app.schemas import (
    ActionExplanationResponse,
    TimelineAction,
    TimelineResponse,
    VideoSummary,
)

DEMO_CACHE_DIR = TEST_PROJECT_DIR / "demo_cache"


class CacheMissingError(Exception):
    pass


def _require_cache():
    if not DEMO_CACHE_DIR.exists():
        raise CacheMissingError(
            f"Demo cache missing at {DEMO_CACHE_DIR}. "
            "Run scripts/export_demo_cache.py first."
        )


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def list_cached_videos() -> list[VideoSummary]:
    _require_cache()
    videos_path = DEMO_CACHE_DIR / "videos.json"
    if not videos_path.exists():
        raise CacheMissingError(f"videos.json not found in {DEMO_CACHE_DIR}")
    data = _read_json(videos_path)
    return [VideoSummary(**item) for item in data]


def get_cached_timeline(video_id: str) -> TimelineResponse:
    _require_cache()
    timeline_path = DEMO_CACHE_DIR / "timelines" / f"{video_id}.json"
    if not timeline_path.exists():
        raise FileNotFoundError(f"No cached timeline for {video_id}")
    data = _read_json(timeline_path)
    return TimelineResponse(**data)


def get_cached_action_explanation(video_id: str, action_id: str) -> ActionExplanationResponse:
    _require_cache()
    explanation_path = DEMO_CACHE_DIR / "explanations" / video_id / f"{action_id}.json"
    if not explanation_path.exists():
        raise FileNotFoundError(f"No cached explanation for {action_id} in {video_id}")
    data = _read_json(explanation_path)
    return ActionExplanationResponse(**data)


def cached_video_exists(video_id: str) -> bool:
    timeline_path = DEMO_CACHE_DIR / "timelines" / f"{video_id}.json"
    return timeline_path.exists()
