from temolog.query import analyze_query, parse_query


def test_parse_then_query_into_two_steps():
    pattern, _ = parse_query("a person hands a bag to a woman and then leaves the room")

    assert pattern.operator == "THEN"
    assert len(pattern.steps) == 2
    assert pattern.steps[0]["predicate"] == "give"
    assert pattern.steps[1]["predicate"] == "leave"


def test_parse_query_normalizes_synonym_to_canonical_predicate():
    pattern, _ = parse_query("a person is jogging")

    assert pattern.steps[0]["predicate"] == "walk"


def test_parse_query_normalizes_human_subjects():
    pattern, _ = parse_query("a boy holds a pen")

    assert pattern.steps[0]["predicate"] == "hold"
    assert pattern.steps[0]["args"]["subject"] == "person"
    assert pattern.steps[0]["args"]["object"] == "pen"


def test_parse_query_supports_new_write_predicate():
    pattern, _ = parse_query("a person writes in a notebook")
    assert pattern.steps[0]["predicate"] == "write"


def test_parse_query_supports_new_drink_predicate():
    pattern, _ = parse_query("a person drinks water")
    assert pattern.steps[0]["predicate"] == "drink"


def test_parse_then_query_supports_wash_then_clean():
    pattern, _ = parse_query("a person washes dishes and then cleans the counter")
    assert pattern.operator == "THEN"
    assert pattern.steps[0]["predicate"] == "wash"
    assert pattern.steps[1]["predicate"] == "clean"


def test_analyze_query_marks_symbolic_temporal_query_high_signal():
    pattern, meta = analyze_query("person gives bag then leaves room")

    assert pattern.operator == "THEN"
    assert meta["resolved_steps"] == 2
    assert meta["total_steps"] == 2
    assert meta["used_fallback"] is True
    assert meta["intent_is_open_ended"] is False
    assert meta["has_detail_phrase"] is False
    assert meta["canonical_action_tokens"] >= 2


def test_analyze_query_marks_open_ended_detail_query():
    pattern, meta = analyze_query("where is bread near sink")

    assert meta["intent_is_open_ended"] is True
    assert meta["has_detail_phrase"] is True


def test_analyze_query_tracks_unresolved_predicate():
    pattern, meta = analyze_query("person zigzags around room")

    assert meta["resolved_steps"] < meta["total_steps"]
    assert meta["used_fallback"] is True


def test_analyze_query_detects_fallback_usage():
    pattern, meta = analyze_query("person gives bag and then leaves")

    assert meta["used_fallback"] is True
    assert pattern.operator == "THEN"
    assert pattern.steps[0]["predicate"] == "give"
    assert pattern.steps[1]["predicate"] == "leave"


def test_parse_query_normalizes_mug_to_cup():
    pattern, _ = parse_query("when did the person hold a mug")
    assert pattern.steps[0]["predicate"] == "hold"
    assert pattern.steps[0]["args"]["object"] == "cup"


def test_parse_query_normalizes_remote_control_to_remote():
    pattern, _ = parse_query("when did the person hold a remote control")
    assert pattern.steps[0]["predicate"] == "hold"
    assert pattern.steps[0]["args"]["object"] == "remote"


def test_parse_query_keyword_fallback_handles_open_door():
    pattern, meta = parse_query("open door")
    assert pattern.steps[0]["predicate"] == "open"
    assert pattern.steps[0]["args"]["object"] == "door"
    assert meta["used_fallback"] is True


def test_keyword_fallback_does_not_add_object_to_sit():
    pattern, _ = parse_query("sit couch")
    assert pattern.steps[0]["predicate"] == "sit"
    assert pattern.steps[0]["args"] == {}


def test_keyword_fallback_does_not_add_object_to_walk():
    pattern, _ = parse_query("walk door")
    assert pattern.steps[0]["predicate"] == "walk"
    assert pattern.steps[0]["args"] == {}
