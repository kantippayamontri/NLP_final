from temolog.matcher import match_pattern
from temolog.types import EventSpan, QueryPattern


def test_match_pattern_returns_single_event_window():
    events = [EventSpan("hold", {"subject": "man", "object": "bag"}, 0.0, 2.0, 0, 2)]
    pattern = QueryPattern(steps=[{"predicate": "hold", "args": {"subject": "man"}}], operator=None)

    results = match_pattern("demo", events, pattern)
    assert len(results) == 1
    assert results[0].start_time == 0.0
    assert results[0].end_time == 2.0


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

    results = match_pattern("demo", events, pattern)
    assert len(results) == 1
    assert "give" in results[0].explanation
    assert results[0].start_time == 3.0
    assert results[0].end_time == 15.0


def test_match_pattern_generic_pronoun_matches_any_subject():
    events = [EventSpan("sit", {"subject": "man"}, 0.0, 2.0, 0, 2)]
    pattern = QueryPattern(steps=[{"predicate": "sit", "args": {"subject": "he"}}], operator=None)

    results = match_pattern("demo", events, pattern)
    assert len(results) == 1
    assert results[0].start_time == 0.0
    assert results[0].end_time == 2.0


def test_match_pattern_returns_all_occurrences():
    events = [
        EventSpan("hold", {"subject": "person", "object": "plate"}, 1.6, 3.2, 8, 16),
        EventSpan("hold", {"subject": "person", "object": "plate"}, 17.4, 17.4, 87, 87),
        EventSpan("hold", {"subject": "person", "object": "plate"}, 21.6, 21.6, 108, 108),
    ]
    pattern = QueryPattern(steps=[{"predicate": "hold", "args": {"subject": "person", "object": "plate"}}], operator=None)

    results = match_pattern("test", events, pattern)
    assert len(results) == 3
    assert results[0].start_time == 1.6
    assert results[1].start_time == 17.4
    assert results[2].start_time == 21.6


def test_match_pattern_no_match_returns_empty_list():
    events = [EventSpan("sit", {"subject": "man"}, 0.0, 2.0, 0, 2)]
    pattern = QueryPattern(steps=[{"predicate": "hold", "args": {"subject": "man"}}], operator=None)

    results = match_pattern("demo", events, pattern)
    assert results == []


def test_match_pattern_returns_all_then_pairs():
    events = [
        EventSpan("hold", {"subject": "person", "object": "plate"}, 1.0, 2.0, 5, 10),
        EventSpan("open", {"subject": "person", "object": "door"}, 3.0, 4.0, 15, 20),
        EventSpan("hold", {"subject": "person", "object": "plate"}, 5.0, 6.0, 25, 30),
        EventSpan("open", {"subject": "person", "object": "door"}, 7.0, 8.0, 35, 40),
    ]
    pattern = QueryPattern(
        steps=[
            {"predicate": "hold", "args": {"subject": "person"}},
            {"predicate": "open", "args": {"subject": "person"}},
        ],
        operator="THEN",
    )

    results = match_pattern("test", events, pattern)
    assert len(results) == 3
    assert results[0].start_time == 1.0 and results[0].end_time == 4.0
    assert results[1].start_time == 1.0 and results[1].end_time == 8.0
    assert results[2].start_time == 5.0 and results[2].end_time == 8.0
