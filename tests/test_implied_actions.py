from temolog.implied_actions import extract_implied_predicates


def test_implied_hold_from_cup_in_hand():
    records = extract_implied_predicates(
        "The boy sits at a table with a cup of coffee in his hand.",
        frame_index=10,
        time_sec=28.6,
    )
    assert len(records) >= 1
    assert records[0].predicate == "hold"
    assert records[0].args == {"subject": "person", "object": "cup"}


def test_implied_hold_normalizes_mug_to_cup():
    records = extract_implied_predicates(
        "A woman has a mug in her hand.",
        frame_index=0,
        time_sec=1.0,
    )
    assert len(records) >= 1
    assert records[0].args["object"] == "cup"


def test_implied_hold_does_not_infer_cup_on_table():
    records = extract_implied_predicates(
        "A cup is on the table.",
        frame_index=0,
        time_sec=1.0,
    )
    assert records == []


def test_implied_hold_handles_coffee_cup_in_hand():
    records = extract_implied_predicates(
        "The image shows a young boy sitting at a wooden table with a cup of coffee in his hand.",
        frame_index=140,
        time_sec=28.6,
    )
    assert len(records) >= 1
    assert records[0].predicate == "hold"
    assert records[0].args["object"] == "cup"


def test_implied_hold_rejects_near_hand():
    records = extract_implied_predicates(
        "A cup is on the table near his hand.",
        frame_index=0,
        time_sec=1.0,
    )
    assert records == []


def test_implied_hold_rejects_with_hand_tool_usage():
    records = extract_implied_predicates(
        "The boy points at a cup with his hand.",
        frame_index=0,
        time_sec=1.0,
    )
    assert records == []
