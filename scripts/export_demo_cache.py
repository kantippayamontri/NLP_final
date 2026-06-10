import json
import sys
from pathlib import Path

# Ensure src/ is on PYTHONPATH so temolog imports work
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from backend.app.demo_store import (
    list_demo_videos,
    get_timeline,
    _load_captions,
    get_demo_events,
)
from backend.app.action_explainer import explain_action
from backend.app.config import TEST_PROJECT_DIR, VIDEOS_DIR

DEMO_CACHE_DIR = TEST_PROJECT_DIR / "demo_cache"


def _serialize(obj):
    """Serialize a pydantic model or other object to JSON-compatible dict."""
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    return obj


def export_all():
    DEMO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    timelines_dir = DEMO_CACHE_DIR / "timelines"
    explanations_dir = DEMO_CACHE_DIR / "explanations"
    timelines_dir.mkdir(parents=True, exist_ok=True)
    explanations_dir.mkdir(parents=True, exist_ok=True)

    videos = list_demo_videos()
    print(f"Exporting {len(videos)} demo videos...")

    # Export video list
    videos_json = [_serialize(v) for v in videos]
    (DEMO_CACHE_DIR / "videos.json").write_text(json.dumps(videos_json, indent=2))
    print(f"  videos.json written ({len(videos)} videos)")

    total_actions = 0
    total_explanations = 0

    for v in videos:
        vid = v.id
        print(f"  Processing {vid}...")

        # Export timeline
        try:
            timeline = get_timeline(vid)
        except Exception as e:
            print(f"    WARNING: timeline failed for {vid}: {e}")
            continue

        (timelines_dir / f"{vid}.json").write_text(
            json.dumps(_serialize(timeline), indent=2)
        )
        total_actions += len(timeline.actions)
        print(f"    timeline: {len(timeline.actions)} actions")

        # Export action explanations
        captions = _load_captions(vid)
        events = get_demo_events(vid)
        video_path = VIDEOS_DIR / f"{vid}.mp4"
        if not video_path.exists():
            video_path = None

        vid_explanations_dir = explanations_dir / vid
        vid_explanations_dir.mkdir(parents=True, exist_ok=True)

        for action in timeline.actions:
            action_id = action.id
            cache_path = vid_explanations_dir / f"{action_id}.json"

            if cache_path.exists():
                total_explanations += 1
                continue

            try:
                explanation = explain_action(
                    vid,
                    action_id,
                    timeline.actions,
                    captions,
                    events,
                    video_path=video_path,
                )
                cache_path.write_text(
                    json.dumps(_serialize(explanation), indent=2)
                )
                total_explanations += 1
            except Exception as e:
                print(f"    WARNING: explain failed for {action_id}: {e}")

        print(f"    explanations: cached {total_explanations} so far")

    print(f"\nDone. Exported {len(videos)} videos, {total_actions} timeline actions, {total_explanations} explanations.")
    print(f"Cache directory: {DEMO_CACHE_DIR}")


if __name__ == "__main__":
    export_all()
