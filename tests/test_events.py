from temolog.events import filter_short_events, merge_predicates_to_events
from temolog.types import EventSpan, PredicateRecord


def _make(fidx: int, t: float, pred: str, **args) -> PredicateRecord:
    return PredicateRecord(
        frame_index=fidx,
        time_sec=t,
        predicate=pred,
        args=args,
        raw_predicate=pred,
    )


def test_merge_adjacent_predicates_into_single_event():
    predicates = [
        _make(0, 0.0, "hold", subject="man", object="bag"),
        _make(1, 0.2, "hold", subject="man", object="bag"),
    ]

    events = merge_predicates_to_events(predicates, gap_threshold=0.4)
    assert len(events) == 1
    assert events[0].start_time == 0.0
    assert events[0].end_time == 0.2


def test_merge_predicates_with_large_frame_gap_at_higher_fps():
    predicates = [
        _make(0, 0.0, "sit", subject="man"),
        _make(6, 0.2, "sit", subject="man"),
        _make(12, 0.4, "sit", subject="man"),
        _make(18, 0.6, "stand", subject="man"),
    ]

    events = merge_predicates_to_events(predicates, gap_threshold=0.4)
    assert len(events) == 2
    assert events[0].type == "sit"
    assert events[0].start_time == 0.0
    assert events[0].end_time == 0.4
    assert events[1].type == "stand"
    assert events[1].start_time == 0.6


def test_gap_exceeding_threshold_splits_event():
    predicates = [
        _make(0, 0.0, "sit", subject="man"),
        _make(1, 0.2, "sit", subject="man"),
        _make(10, 1.0, "sit", subject="man"),
        _make(11, 1.2, "sit", subject="man"),
    ]

    events = merge_predicates_to_events(predicates, gap_threshold=0.4)
    assert len(events) == 2
    assert events[0].start_time == 0.0
    assert events[0].end_time == 0.2
    assert events[1].start_time == 1.0
    assert events[1].end_time == 1.2


def test_interleaved_predicates_merge_correctly():
    """Florence-2 produces sit+hold alternating — each merges independently."""
    predicates = [
        _make(0, 0.0, "sit", subject="boy"),
        _make(0, 0.0, "hold", subject="he", object="pen"),
        _make(1, 0.2, "sit", subject="boy"),
        _make(1, 0.2, "hold", subject="he", object="pen"),
        _make(2, 0.4, "sit", subject="boy"),
        _make(2, 0.4, "hold", subject="he", object="pen"),
        _make(3, 0.6, "sit", subject="boy"),
        _make(3, 0.6, "hold", subject="he", object="pen"),
        _make(4, 0.8, "sit", subject="boy"),
        _make(4, 0.8, "hold", subject="he", object="pen"),
        _make(5, 1.0, "sit", subject="boy"),
    ]
    events = merge_predicates_to_events(predicates, gap_threshold=0.4)

    sit_events = [e for e in events if e.type == "sit"]
    hold_events = [e for e in events if e.type == "hold"]

    assert len(sit_events) == 1, f"expected 1 sit event, got {len(sit_events)}"
    assert sit_events[0].start_time == 0.0
    assert sit_events[0].end_time == 1.0

    assert len(hold_events) == 1, f"expected 1 hold event, got {len(hold_events)}"
    assert hold_events[0].start_time == 0.0
    assert hold_events[0].end_time == 0.8


def test_subject_normalization_merges_human_subjects():
    preds = [
        _make(0, 0.0, "sit", subject="boy"),
        _make(1, 0.2, "sit", subject="man"),
        _make(2, 0.4, "sit", subject="he"),
    ]
    events = merge_predicates_to_events(preds, gap_threshold=0.4)
    assert len(events) == 1
    assert events[0].args["subject"] == "person"
    assert events[0].start_time == 0.0
    assert events[0].end_time == 0.4
    assert events[0].type == "sit"


def test_subject_normalization_preserves_non_human():
    preds = [
        _make(0, 0.0, "hold", subject="he", object="pen"),
        _make(1, 0.2, "hold", subject="boy", object="pen"),
    ]
    events = merge_predicates_to_events(preds, gap_threshold=0.4)
    assert len(events) == 1
    assert events[0].args["subject"] == "person"
    assert events[0].args["object"] == "pen"


def test_gap_split_within_same_type():
    """Same predicate with a time gap larger than threshold → two events."""
    predicates = [
        _make(0, 0.0, "walk", subject="man"),
        _make(1, 0.2, "walk", subject="man"),
        _make(10, 0.8, "walk", subject="man"),   # gap 0.6s from prev
        _make(11, 1.0, "walk", subject="man"),
    ]

    events = merge_predicates_to_events(predicates, gap_threshold=1.0)
    assert len(events) == 1, "gap 0.6s < 1.0 threshold → 1 event"

    events = merge_predicates_to_events(predicates, gap_threshold=0.4)
    assert len(events) == 2, "gap 0.6s > 0.4 threshold → 2 events"


def test_filter_short_events_removes_zero_duration():
    events = [
        EventSpan("hold", {"subject": "person", "object": "plate"}, 1.6, 3.2, 8, 16),
        EventSpan("hold", {"subject": "person", "object": "plate"}, 17.4, 17.4, 87, 87),
        EventSpan("hold", {"subject": "person", "object": "plate"}, 21.6, 21.6, 108, 108),
    ]
    filtered = filter_short_events(events, min_duration=0.4)
    assert len(filtered) == 1
    assert filtered[0].start_time == 1.6
    assert filtered[0].end_time == 3.2


def test_filter_short_events_keeps_long_events():
    events = [
        EventSpan("sit", {"subject": "person"}, 0.0, 2.0, 0, 10),
        EventSpan("walk", {"subject": "person"}, 3.0, 5.0, 15, 25),
    ]
    filtered = filter_short_events(events, min_duration=0.4)
    assert len(filtered) == 2
