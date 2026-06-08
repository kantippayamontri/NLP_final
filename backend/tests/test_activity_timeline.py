from temolog.types import EventSpan

from backend.app.activity_timeline import (
    canonical_activity_type,
    build_activity_timeline,
    CANONICAL_ACTIONS,
)


def test_canonical_actions_imported():
    assert "draw" in CANONICAL_ACTIONS
    assert "hold" in CANONICAL_ACTIONS
    assert "walk" in CANONICAL_ACTIONS
    assert "drink" in CANONICAL_ACTIONS


def test_canonical_activity_type_maps_known_predicate():
    assert canonical_activity_type("draw") == "draw"
    assert canonical_activity_type("hold") == "hold"
    assert canonical_activity_type("walk") == "walk"


def test_canonical_activity_type_maps_aliases():
    assert canonical_activity_type("drawing") == "draw"
    assert canonical_activity_type("holding") == "hold"
    assert canonical_activity_type("walking") == "walk"
    assert canonical_activity_type("picking up") == "take"
    assert canonical_activity_type("writing") == "write"


def test_canonical_activity_type_unknown_predicate_returns_none():
    assert canonical_activity_type("blerg") is None
    assert canonical_activity_type("") is None


def test_canonical_activity_type_case_insensitive():
    assert canonical_activity_type("DRAW") == "draw"
    assert canonical_activity_type("Hold") == "hold"


def _make_event(predicate: str, start: float, end: float, obj: str = "", subject: str = "person") -> EventSpan:
    args = {"subject": subject}
    if obj:
        args["object"] = obj
    return EventSpan(
        type=predicate,
        args=args,
        start_time=start,
        end_time=end,
        frame_start=0,
        frame_end=0,
    )


def test_hold_object_variants_collapse_to_hold():
    events = [
        _make_event("hold", 1.0, 2.0, obj="box"),
        _make_event("hold", 2.5, 3.5, obj="container"),
        _make_event("hold", 4.0, 5.0, obj="device"),
    ]
    result = build_activity_timeline(events, max_actions=10, min_total_duration=0.0)
    hold_actions = [a for a in result if a.activity_type == "hold"]
    assert len(hold_actions) >= 1
    for a in hold_actions:
        assert a.name == "hold"


def test_repeated_draw_events_merge():
    events = [_make_event("draw", i * 0.1, i * 0.1 + 0.05) for i in range(30)]
    result = build_activity_timeline(events, max_actions=10, min_total_duration=0.0)
    draw_actions = [a for a in result if a.activity_type == "draw"]
    assert len(draw_actions) < len(events)
    assert len(draw_actions) >= 1
    total_raw = sum(a.raw_event_count for a in draw_actions)
    assert total_raw == len(events)


def test_mixed_predicates_produce_multiple_activity_types():
    events = [
        _make_event("hold", 0.0, 1.0),
        _make_event("walk", 1.5, 3.0),
        _make_event("draw", 3.5, 5.0),
        _make_event("hold", 5.5, 6.0),
    ]
    result = build_activity_timeline(events, max_actions=10, min_total_duration=0.0)
    types = {a.activity_type for a in result}
    assert "hold" in types
    assert "walk" in types
    assert "draw" in types


def test_unknown_predicates_are_filtered():
    events = [
        _make_event("blerg", 0.0, 1.0),
        _make_event("hold", 2.0, 3.0),
        _make_event("whatever", 4.0, 5.0),
    ]
    result = build_activity_timeline(events, max_actions=10, min_total_duration=0.0)
    types = {a.activity_type for a in result}
    assert "blerg" not in types
    assert "whatever" not in types
    assert "hold" in types


def test_evidence_includes_raw_event_info():
    events = [_make_event("hold", 1.0, 2.0, obj="box")]
    result = build_activity_timeline(events, max_actions=10, min_total_duration=0.0)
    assert len(result) >= 1
    assert any("hold" in line for line in result[0].evidence)


def test_merge_indicator_in_evidence_for_multi_event_block():
    events = [
        _make_event("hold", 1.0, 1.5, obj="box"),
        _make_event("hold", 1.7, 2.2, obj="container"),
    ]
    result = build_activity_timeline(events, max_actions=10, min_total_duration=0.0)
    hold = [a for a in result if a.activity_type == "hold"]
    assert len(hold) >= 1
    if hold[0].raw_event_count > 1:
        assert any("Merged" in line for line in hold[0].evidence)


def test_empty_events_returns_empty_list():
    result = build_activity_timeline([], max_actions=10, min_total_duration=0.0)
    assert result == []


def test_max_actions_cap():
    events = []
    for i in range(20):
        events.append(_make_event("hold", i, i + 0.5))
        events.append(_make_event("draw", i + 10, i + 10.5))
        events.append(_make_event("walk", i + 20, i + 20.5))
    result = build_activity_timeline(events, max_actions=4, min_total_duration=0.0)
    assert len(result) <= 4


def test_min_duration_filters_short_events():
    events = [
        _make_event("hold", 0.0, 0.1),
        _make_event("draw", 0.0, 5.0),
    ]
    result = build_activity_timeline(events, max_actions=10, min_total_duration=1.0)
    types = {a.activity_type for a in result}
    assert "hold" not in types
    assert "draw" in types


def test_each_timeline_action_has_required_fields():
    events = [_make_event("hold", 1.0, 2.0)]
    result = build_activity_timeline(events, max_actions=10, min_total_duration=0.0)
    for a in result:
        assert a.id
        assert a.activity_type
        assert a.name
        assert a.predicate
        assert isinstance(a.args, dict)
        assert a.start <= a.end
        assert 0.0 <= a.confidence <= 1.0
        assert a.raw_event_count >= 1
        assert isinstance(a.verified, bool)
        assert isinstance(a.evidence, list)


def test_demo_priority_actions_sort_first():
    events = [
        _make_event("hold", 0.0, 10.0),
        _make_event("draw", 5.0, 6.0),
        _make_event("walk", 7.0, 8.0),
    ]
    result = build_activity_timeline(events, max_actions=10, min_total_duration=0.0)
    assert len(result) >= 2
    first_types = [a.activity_type for a in result[:2]]
    assert "hold" not in first_types
