from temolog.logic import dep_to_logic
from temolog.parsing import parse_text


def test_extract_give_predicate():
    doc = parse_text("A man hands a bag to a woman.")
    records = dep_to_logic(doc, frame_index=0, time_sec=0.0)

    assert records[0].predicate == "give"
    assert records[0].args == {"subject": "man", "recipient": "woman", "object": "bag"}


def test_extract_leave_predicate():
    doc = parse_text("The man leaves the room.")
    records = dep_to_logic(doc, frame_index=3, time_sec=3.0)

    assert records[0].predicate == "leave"
    assert records[0].args["subject"] == "man"


def test_extract_jogging_predicate_normalizes_to_walk():
    doc = parse_text("A person is jogging.")
    records = dep_to_logic(doc, frame_index=0, time_sec=0.0)

    assert records[0].predicate == "walk"
    assert records[0].raw_predicate == "jog"
    assert records[0].normalization_source == "manual"
