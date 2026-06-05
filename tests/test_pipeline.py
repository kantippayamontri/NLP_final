from temolog.events import merge_predicates_to_events
from temolog.matcher import match_pattern
from temolog.query import parse_query
from temolog.types import PredicateRecord


def test_symbolic_pipeline_finds_then_match_from_predicates():
    predicates = [
        PredicateRecord("give", {"subject": "man", "recipient": "woman", "object": "bag"}, 3.0, 3),
        PredicateRecord("leave", {"subject": "man", "location": "room"}, 12.0, 12),
    ]
    events = merge_predicates_to_events(predicates)
    pattern, _ = parse_query("a man gives a bag to a woman and then leaves the room")
    results = match_pattern("demo", events, pattern)

    assert len(results) == 1
    assert results[0].start_time == 3.0
    assert results[0].end_time == 12.0
