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
