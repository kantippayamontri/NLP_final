from temolog.query import parse_query


def test_parse_then_query_into_two_steps():
    pattern = parse_query("a person hands a bag to a woman and then leaves the room")

    assert pattern.operator == "THEN"
    assert len(pattern.steps) == 2
    assert pattern.steps[0]["predicate"] == "give"
    assert pattern.steps[1]["predicate"] == "leave"


def test_parse_query_normalizes_synonym_to_canonical_predicate():
    pattern = parse_query("a person is jogging")

    assert pattern.steps[0]["predicate"] == "walk"


def test_parse_query_normalizes_human_subjects():
    pattern = parse_query("a boy holds a pen")

    assert pattern.steps[0]["predicate"] == "hold"
    assert pattern.steps[0]["args"]["subject"] == "person"
    assert pattern.steps[0]["args"]["object"] == "pen"


def test_parse_query_supports_new_write_predicate():
    pattern = parse_query("a person writes in a notebook")
    assert pattern.steps[0]["predicate"] == "write"


def test_parse_query_supports_new_drink_predicate():
    pattern = parse_query("a person drinks water")
    assert pattern.steps[0]["predicate"] == "drink"


def test_parse_then_query_supports_wash_then_clean():
    pattern = parse_query("a person washes dishes and then cleans the counter")
    assert pattern.operator == "THEN"
    assert pattern.steps[0]["predicate"] == "wash"
    assert pattern.steps[1]["predicate"] == "clean"
