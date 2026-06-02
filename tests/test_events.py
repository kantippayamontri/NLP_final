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
