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


def test_implied_hold_normalizes_remote_control_to_remote():
    records = extract_implied_predicates(
        "A man has a remote control in his hand.",
        frame_index=0,
        time_sec=1.0,
    )

    assert len(records) == 1
    assert records[0].predicate == "hold"
    assert records[0].args == {"subject": "person", "object": "remote"}


def test_implied_hold_normalizes_vacuum_cleaner_to_vacuum():
    records = extract_implied_predicates(
        "A man has a vacuum cleaner in his hand.",
        frame_index=0,
        time_sec=1.0,
    )

    assert len(records) == 1
    assert records[0].predicate == "hold"
    assert records[0].args == {"subject": "person", "object": "vacuum"}


def test_implied_hold_normalizes_water_bottle_to_bottle():
    records = extract_implied_predicates(
        "A woman has a water bottle in her hand.",
        frame_index=0,
        time_sec=1.0,
    )

    assert len(records) == 1
    assert records[0].predicate == "hold"
    assert records[0].args == {"subject": "person", "object": "bottle"}


def test_implied_hold_rejects_head_in_hands():
    records = extract_implied_predicates(
        "The boy has his head in his hands.",
        frame_index=0,
        time_sec=1.0,
    )

    assert records == []


def test_implied_hold_llm_fallback_disabled_by_default(monkeypatch):
    called = False

    def fake_fallback(text):
        nonlocal called
        called = True
        return "remote control"

    monkeypatch.setattr(
        "temolog.implied_actions._extract_object_with_small_llm",
        fake_fallback,
    )

    records = extract_implied_predicates(
        "A man has something near his hand.",
        frame_index=0,
        time_sec=1.0,
    )

    assert called is False
    assert records == []


def test_implied_hold_normalizes_small_orange_cup_to_cup():
    records = extract_implied_predicates(
        "A boy has a small orange cup in his hand.",
        frame_index=0,
        time_sec=1.0,
    )

    assert len(records) == 1
    assert records[0].predicate == "hold"
    assert records[0].args["object"] == "cup"


def test_implied_hold_normalizes_black_remote_control_to_remote():
    records = extract_implied_predicates(
        "A man has a black remote control in his hand.",
        frame_index=0,
        time_sec=1.0,
    )

    assert len(records) == 1
    assert records[0].args["object"] == "remote"


def test_implied_hold_normalizes_blue_water_bottle_to_bottle():
    records = extract_implied_predicates(
        "A woman has a blue water bottle in her hand.",
        frame_index=0,
        time_sec=1.0,
    )

    assert len(records) == 1
    assert records[0].args["object"] == "bottle"


def test_implied_hold_llm_fallback_when_enabled(monkeypatch):
    monkeypatch.setattr(
        "temolog.implied_actions._extract_object_with_small_llm",
        lambda text: "remote control",
    )

    records = extract_implied_predicates(
        "A man has something in his hand.",
        frame_index=0,
        time_sec=1.0,
        use_llm_fallback=True,
    )

    assert len(records) == 1
    assert records[0].predicate == "hold"
    assert records[0].args == {"subject": "person", "object": "remote"}
    assert records[0].normalization_source == "llm_fallback"


def test_implied_hold_llm_fallback_normalizes_object_phrase(monkeypatch):
    monkeypatch.setattr(
        "temolog.implied_actions._extract_object_with_small_llm",
        lambda text: "small orange cup",
    )

    records = extract_implied_predicates(
        "A man has something in his hand.",
        frame_index=0,
        time_sec=1.0,
        use_llm_fallback=True,
    )

    assert len(records) == 1
    assert records[0].args["object"] == "cup"
    assert records[0].normalization_source == "llm_fallback"
