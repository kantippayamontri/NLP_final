from temolog.matcher import match_pattern
from temolog.types import EventSpan, QueryPattern


def test_match_pattern_returns_single_event_window():
    events = [EventSpan("hold", {"subject": "man", "object": "bag"}, 0.0, 2.0, 0, 2)]
    pattern = QueryPattern(steps=[{"predicate": "hold", "args": {"subject": "man"}}], operator=None)

    result = match_pattern("demo", events, pattern)
    assert result.start_time == 0.0
    assert result.end_time == 2.0


def test_match_pattern_preserves_subject_binding_for_then_queries():
    events = [
        EventSpan("give", {"subject": "man", "recipient": "woman", "object": "bag"}, 3.0, 6.0, 3, 6),
        EventSpan("leave", {"subject": "man", "location": "room"}, 12.0, 15.0, 12, 15),
    ]
    pattern = QueryPattern(
        steps=[
            {"predicate": "give", "args": {"subject": "man"}},
            {"predicate": "leave", "args": {"subject": "man"}},
        ],
        operator="THEN",
    )

    result = match_pattern("demo", events, pattern)
    assert "give" in result.explanation
    assert result.start_time == 3.0
    assert result.end_time == 15.0


def test_match_pattern_generic_pronoun_matches_any_subject():
    events = [EventSpan("sit", {"subject": "man"}, 0.0, 2.0, 0, 2)]
    pattern = QueryPattern(steps=[{"predicate": "sit", "args": {"subject": "he"}}], operator=None)

    result = match_pattern("demo", events, pattern)
    assert result.start_time == 0.0
    assert result.end_time == 2.0
