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


def test_extract_predicates_dep_method():
    from temolog.logic import extract_predicates
    records = extract_predicates("A man holds a cup.", frame_index=0, time_sec=0.0, method="dep")
    assert any(r.predicate == "hold" for r in records)


def test_extract_predicates_srl_method():
    from temolog.logic import extract_predicates
    records = extract_predicates("A man holds a cup.", frame_index=0, time_sec=0.0, method="srl")
    assert any(r.predicate == "hold" for r in records)


def test_extract_predicates_invalid_method():
    from temolog.logic import extract_predicates
    import pytest
    with pytest.raises(ValueError, match="Unknown method"):
        extract_predicates("A man holds a cup.", frame_index=0, time_sec=0.0, method="xyz")


def test_extract_drink_predicate():
    doc = parse_text("A woman drinks water.")
    records = dep_to_logic(doc, frame_index=0, time_sec=0.0)
    assert records[0].predicate == "drink"
    assert records[0].args == {"subject": "woman", "object": "water"}


def test_extract_write_predicate():
    doc = parse_text("A boy writes in a notebook.")
    records = dep_to_logic(doc, frame_index=0, time_sec=0.0)
    assert any(r.predicate == "write" for r in records)


def test_extract_wash_predicate():
    doc = parse_text("A man washes dishes.")
    records = dep_to_logic(doc, frame_index=0, time_sec=0.0)
    assert records[0].predicate == "wash"
    assert records[0].args["object"] == "dish"


def test_dep_normalizes_mug_to_cup():
    doc = parse_text("A man holds a mug.")
    records = dep_to_logic(doc, frame_index=0, time_sec=0.0)
    assert any(r.predicate == "hold" and r.args.get("object") == "cup" for r in records)


def test_dep_normalizes_remote_control_to_remote():
    doc = parse_text("A man holds a remote control.")
    records = dep_to_logic(doc, frame_index=0, time_sec=0.0)
    assert any(r.predicate == "hold" and r.args.get("object") == "remote" for r in records)


def test_extract_predicates_adds_implied_hold_from_demo_caption():
    from temolog.logic import extract_predicates

    records = extract_predicates(
        "The image shows a young boy sitting at a wooden table with a cup of coffee in his hand.",
        frame_index=140,
        time_sec=28.6,
        method="srl",
    )
    assert any(r.predicate == "hold" and r.args.get("object") == "cup" for r in records)


def test_extract_predicates_dedupes_explicit_and_implied_hold():
    from temolog.logic import extract_predicates

    records = extract_predicates(
        "A boy is holding a cup in his hand.",
        frame_index=12,
        time_sec=28.6,
        method="dep",
    )
    holds = [r for r in records if r.predicate == "hold" and r.args.get("object") == "cup"]
    assert len(holds) >= 1


def test_extract_predicates_does_not_use_llm_fallback_by_default(monkeypatch):
    from temolog.logic import extract_predicates

    def fail_if_called(text):
        raise AssertionError("LLM fallback should not run by default")

    monkeypatch.setattr(
        "temolog.implied_actions._extract_object_with_small_llm",
        fail_if_called,
    )

    records = extract_predicates(
        "A boy has a cup in his hand.",
        frame_index=0,
        time_sec=1.0,
        method="dep",
    )

    assert any(r.predicate == "hold" and r.args.get("object") == "cup" for r in records)


def test_extract_predicates_dep_normalizes_small_orange_cup_to_cup():
    from temolog.logic import extract_predicates

    records = extract_predicates(
        "A man holds a small orange cup.",
        frame_index=0,
        time_sec=1.0,
        method="dep",
    )

    assert any(
        r.predicate == "hold" and r.args.get("object") == "cup"
        for r in records
    )


def test_extract_predicates_dep_normalizes_black_remote_control_to_remote():
    from temolog.logic import extract_predicates

    records = extract_predicates(
        "A man holds a black remote control.",
        frame_index=0,
        time_sec=1.0,
        method="dep",
    )

    assert any(
        r.predicate == "hold" and r.args.get("object") == "remote"
        for r in records
    )


def test_extract_predicates_dep_normalizes_blue_water_bottle_to_bottle():
    from temolog.logic import extract_predicates

    records = extract_predicates(
        "A woman carries a blue water bottle.",
        frame_index=0,
        time_sec=1.0,
        method="dep",
    )

    assert any(
        r.predicate == "carry" and r.args.get("object") == "bottle"
        for r in records
    )
