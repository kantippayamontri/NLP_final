from temolog.events import merge_predicates_to_events
from temolog.types import PredicateRecord


def test_merge_adjacent_predicates_into_single_event():
    predicates = [
        PredicateRecord("hold", {"subject": "man", "object": "bag"}, 0.0, 0),
        PredicateRecord("hold", {"subject": "man", "object": "bag"}, 1.0, 1),
    ]

    events = merge_predicates_to_events(predicates)
    assert len(events) == 1
    assert events[0].start_time == 0.0
    assert events[0].end_time == 1.0


def test_merge_predicates_with_large_frame_gap_at_higher_fps():
    """Consecutive sampled frames at 5 FPS have ~6 frame indices apart.

    The merge logic should group them as one event because they are
    consecutive observations of the same action.
    """
    predicates = [
        PredicateRecord("sit", {"subject": "man"}, 0.0, 0),
        PredicateRecord("sit", {"subject": "man"}, 0.2, 6),
        PredicateRecord("sit", {"subject": "man"}, 0.4, 12),
        PredicateRecord("stand", {"subject": "man"}, 0.6, 18),
    ]

    events = merge_predicates_to_events(predicates)
    assert len(events) == 2
    assert events[0].type == "sit"
    assert events[0].start_time == 0.0
    assert events[0].end_time == 0.4
    assert events[1].type == "stand"
    assert events[1].start_time == 0.6
