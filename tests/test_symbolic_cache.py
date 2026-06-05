from pathlib import Path

from temolog.types import CaptionRecord, EventSpan


def _sample_captions():
    return [
        CaptionRecord(video_id="demo", frame_index=0, time_sec=0.0, text="a person sits", model="florence2"),
        CaptionRecord(video_id="demo", frame_index=1, time_sec=0.2, text="a person holds a pen", model="florence2"),
    ]


def test_get_or_build_events_writes_disk_cache(tmp_path: Path):
    from temolog.symbolic_cache import get_or_build_events

    calls = {"count": 0}

    def builder():
        calls["count"] += 1
        return [
            EventSpan(
                type="sit",
                args={"subject": "person"},
                start_time=0.0,
                end_time=0.6,
                frame_start=0,
                frame_end=3,
            )
        ]

    events, cache_hit, cache_path = get_or_build_events(
        video_id="demo",
        captions=_sample_captions(),
        model="florence2",
        method="srl",
        gap_threshold=0.6,
        min_event_duration=0.4,
        cache_dir=tmp_path,
        builder=builder,
    )

    assert calls["count"] == 1
    assert cache_hit is False
    assert cache_path.exists()
    assert events[0].type == "sit"


def test_get_or_build_events_reuses_disk_cache_after_memory_reset(tmp_path: Path):
    import temolog.symbolic_cache as symbolic_cache

    calls = {"count": 0}

    def builder():
        calls["count"] += 1
        return [
            EventSpan(
                type="hold",
                args={"subject": "person", "object": "pen"},
                start_time=0.0,
                end_time=0.6,
                frame_start=0,
                frame_end=3,
            )
        ]

    symbolic_cache.get_or_build_events(
        video_id="demo",
        captions=_sample_captions(),
        model="florence2",
        method="srl",
        gap_threshold=0.6,
        min_event_duration=0.4,
        cache_dir=tmp_path,
        builder=builder,
    )
    symbolic_cache._EVENT_CACHE.clear()

    events, cache_hit, _ = symbolic_cache.get_or_build_events(
        video_id="demo",
        captions=_sample_captions(),
        model="florence2",
        method="srl",
        gap_threshold=0.6,
        min_event_duration=0.4,
        cache_dir=tmp_path,
        builder=builder,
    )

    assert calls["count"] == 1
    assert cache_hit is True
    assert events[0].args["object"] == "pen"


def test_get_or_build_events_invalidates_when_caption_text_changes(tmp_path: Path):
    from temolog.symbolic_cache import build_symbolic_cache_path

    base = _sample_captions()
    changed = [
        CaptionRecord(video_id="demo", frame_index=0, time_sec=0.0, text="a person stands", model="florence2"),
        base[1],
    ]

    path_a = build_symbolic_cache_path(tmp_path, "demo", base, "florence2", "srl", 0.6, 0.4)
    path_b = build_symbolic_cache_path(tmp_path, "demo", changed, "florence2", "srl", 0.6, 0.4)

    assert path_a != path_b
