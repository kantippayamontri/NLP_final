import json
from pathlib import Path

from temolog.captioning import load_cached_captions
from temolog.events import filter_short_events, merge_predicates_to_events
from temolog.logic import extract_predicates
from temolog.symbolic_cache import get_or_build_events
from temolog.types import CaptionRecord, EventSpan

from backend.app.config import (
    BACKEND_CACHE_DIR,
    CAPTIONS_DIR,
    DEFAULT_GAP_THRESHOLD,
    DEFAULT_METHOD,
    DEFAULT_MIN_EVENT_DURATION,
    DEFAULT_MODEL,
    DEFAULT_VIDEO_ID,
    VIDEOS_DIR,
)
from backend.app.action_recheck import (
    apply_recheck_cache,
    load_recheck_cache,
    recheck_actions,
    save_recheck_cache,
)
from backend.app.activity_timeline import build_activity_timeline
from backend.app.schemas import TimelineAction, TimelineResponse, VideoSummary

_captions_cache: dict[str, list[CaptionRecord]] = {}
_events_cache: dict[str, list[EventSpan]] = {}
_paired_ids: list[str] = []


def _discover_paired() -> list[str]:
    global _paired_ids
    if _paired_ids:
        return _paired_ids

    video_ids = {
        p.stem
        for p in VIDEOS_DIR.glob("*.mp4")
        if p.is_file()
    }
    caption_ids = set()
    for p in CAPTIONS_DIR.glob("*_florence2.json"):
        stem = p.stem
        if stem.endswith("_florence2"):
            caption_ids.add(stem[: -len("_florence2")])

    _paired_ids = sorted(video_ids & caption_ids)
    return _paired_ids


def list_demo_videos() -> list[VideoSummary]:
    paired = _discover_paired()
    summaries: list[VideoSummary] = []
    for vid in paired:
        caps = _load_captions(vid)
        duration = max((c.time_sec for c in caps), default=0.0)
        summaries.append(
            VideoSummary(
                id=vid,
                video_url=f"/media/{vid}.mp4",
                caption_count=len(caps),
                duration=round(duration, 1),
                caption_model=DEFAULT_MODEL,
            )
        )
    return summaries


def _load_captions(video_id: str) -> list[CaptionRecord]:
    if video_id in _captions_cache:
        return _captions_cache[video_id]
    cache_path = CAPTIONS_DIR / f"{video_id}_{DEFAULT_MODEL}.json"
    if not cache_path.exists():
        raise FileNotFoundError(f"No caption cache for {video_id}")
    captions = load_cached_captions(cache_path)
    _captions_cache[video_id] = captions
    return captions


def _build_events(video_id: str, captions: list[CaptionRecord]) -> list[EventSpan]:
    def builder():
        predicates = []
        for cap in captions:
            preds = extract_predicates(
                cap.text,
                frame_index=cap.frame_index,
                time_sec=cap.time_sec,
                method=DEFAULT_METHOD,
            )
            predicates.extend(preds)
        events = merge_predicates_to_events(predicates, gap_threshold=DEFAULT_GAP_THRESHOLD)
        return filter_short_events(events, min_duration=DEFAULT_MIN_EVENT_DURATION)

    events, _cache_hit, _cache_path = get_or_build_events(
        video_id=video_id,
        captions=captions,
        model=DEFAULT_MODEL,
        method=DEFAULT_METHOD,
        gap_threshold=DEFAULT_GAP_THRESHOLD,
        min_event_duration=DEFAULT_MIN_EVENT_DURATION,
        cache_dir=BACKEND_CACHE_DIR / "symbolic",
        builder=builder,
    )
    return events


def get_demo_events(video_id: str) -> list[EventSpan]:
    if video_id in _events_cache:
        return _events_cache[video_id]
    captions = _load_captions(video_id)
    events = _build_events(video_id, captions)
    _events_cache[video_id] = events
    return events


def _resolve_video_path(video_id: str) -> Path | None:
    candidate = VIDEOS_DIR / f"{video_id}.mp4"
    if candidate.exists():
        return candidate
    return None


def get_timeline(video_id: str) -> TimelineResponse:
    captions = _load_captions(video_id)
    events = get_demo_events(video_id)
    duration = max((c.time_sec for c in captions), default=0.0)

    actions = build_activity_timeline(events)

    recheck_cache = load_recheck_cache(BACKEND_CACHE_DIR, video_id)
    if recheck_cache is not None:
        apply_recheck_cache(actions, recheck_cache)
    else:
        video_path = _resolve_video_path(video_id)
        actions = recheck_actions(
            video_id,
            video_path,
            actions,
            video_duration=duration,
            frame_cache_dir=Path("artifacts/frames"),
            use_vlm=video_path is not None,
        )
        save_recheck_cache(BACKEND_CACHE_DIR, video_id, actions)

    return TimelineResponse(
        video_id=video_id,
        video_url=f"/media/{video_id}.mp4",
        duration=round(duration, 1),
        actions=actions,
    )


def _event_display_name(ev: EventSpan) -> str:
    obj = ev.args.get("object", "")
    return f"{ev.type} {obj}".strip() if obj else ev.type


def video_is_known(video_id: str) -> bool:
    return video_id in _discover_paired()
