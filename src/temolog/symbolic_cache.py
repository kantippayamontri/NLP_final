import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from temolog.types import CaptionRecord, EventSpan

_EVENT_CACHE: dict[str, list[EventSpan]] = {}


def _format_cache_float(value: float) -> str:
    return format(value, ".12g")


def _fingerprint_captions(captions: list[CaptionRecord]) -> str:
    payload = [
        {
            "frame_index": c.frame_index,
            "time_sec": c.time_sec,
            "text": c.text,
            "model": c.model,
        }
        for c in captions
    ]
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def build_symbolic_cache_path(
    cache_dir: Path,
    video_id: str,
    captions: list[CaptionRecord],
    model: str,
    method: str,
    gap_threshold: float,
    min_event_duration: float,
) -> Path:
    fingerprint = _fingerprint_captions(captions)
    name = (
        f"{video_id}_{model}_{method}_"
        f"gap{_format_cache_float(gap_threshold)}_"
        f"mindur{_format_cache_float(min_event_duration)}_{fingerprint}.json"
    )
    return cache_dir / name


def load_cached_events(cache_path: Path) -> list[EventSpan]:
    payload = json.loads(cache_path.read_text())
    return [EventSpan(**item) for item in payload["events"]]


def save_cached_events(cache_path: Path, events: list[EventSpan]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"events": [asdict(event) for event in events]}
    cache_path.write_text(json.dumps(payload, indent=2))


def get_or_build_events(
    *,
    video_id: str,
    captions: list[CaptionRecord],
    model: str,
    method: str,
    gap_threshold: float,
    min_event_duration: float,
    cache_dir: Path,
    builder,
) -> tuple[list[EventSpan], bool, Path]:
    cache_path = build_symbolic_cache_path(
        cache_dir,
        video_id,
        captions,
        model,
        method,
        gap_threshold,
        min_event_duration,
    )
    cache_key = str(cache_path.resolve())

    if cache_key in _EVENT_CACHE:
        return _EVENT_CACHE[cache_key], True, cache_path

    if cache_path.exists():
        events = load_cached_events(cache_path)
        _EVENT_CACHE[cache_key] = events
        return events, True, cache_path

    events = builder()
    save_cached_events(cache_path, events)
    _EVENT_CACHE[cache_key] = events
    return events, False, cache_path
