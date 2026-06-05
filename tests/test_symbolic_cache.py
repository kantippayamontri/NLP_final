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


def test_get_or_build_events_does_not_reuse_cache_for_close_thresholds(tmp_path: Path):
    import temolog.symbolic_cache as symbolic_cache

    calls = {"count": 0}

    def builder_sit():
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

    def builder_stand():
        calls["count"] += 1
        return [
            EventSpan(
                type="stand",
                args={"subject": "person"},
                start_time=0.0,
                end_time=1.0,
                frame_start=0,
                frame_end=5,
            )
        ]

    symbolic_cache.get_or_build_events(
        video_id="demo",
        captions=_sample_captions(),
        model="florence2",
        method="srl",
        gap_threshold=0.601,
        min_event_duration=0.4,
        cache_dir=tmp_path,
        builder=builder_sit,
    )
    symbolic_cache._EVENT_CACHE.clear()

    events, cache_hit, _ = symbolic_cache.get_or_build_events(
        video_id="demo",
        captions=_sample_captions(),
        model="florence2",
        method="srl",
        gap_threshold=0.604,
        min_event_duration=0.4,
        cache_dir=tmp_path,
        builder=builder_stand,
    )

    assert calls["count"] == 2
    assert cache_hit is False
    assert events[0].type == "stand"


from temolog.captioning import load_cached_captions
from temolog.events import filter_short_events, merge_predicates_to_events
from temolog.logic import extract_predicates
from temolog.symbolic_cache import get_or_build_events


def test_real_caption_events_reuse_persistent_cache(tmp_path):
    captions = load_cached_captions(Path("test_nlp_project/captions/0A8CF_florence2.json"))[:8]
    calls = {"count": 0}

    def builder():
        calls["count"] += 1
        predicates = []
        for cap in captions:
            predicates.extend(
                extract_predicates(cap.text, cap.frame_index, cap.time_sec, method="srl")
            )
        events = merge_predicates_to_events(predicates, gap_threshold=0.6)
        return filter_short_events(events, min_duration=0.4)

    events1, cache_hit1, _ = get_or_build_events(
        video_id="0A8CF",
        captions=captions,
        model="florence2",
        method="srl",
        gap_threshold=0.6,
        min_event_duration=0.4,
        cache_dir=tmp_path,
        builder=builder,
    )
    first_calls = calls["count"]

    events2, cache_hit2, _ = get_or_build_events(
        video_id="0A8CF",
        captions=captions,
        model="florence2",
        method="srl",
        gap_threshold=0.6,
        min_event_duration=0.4,
        cache_dir=tmp_path,
        builder=builder,
    )

    assert cache_hit1 is False
    assert cache_hit2 is True
    assert events1
    assert events2
    assert calls["count"] == first_calls
