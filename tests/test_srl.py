from temolog.srl import srl_to_logic
from temolog.types import PredicateRecord


def test_srl_hold_predicate():
    records = srl_to_logic("A man is holding a cup.", frame_index=0, time_sec=0.0)
    assert len(records) >= 1
    r = records[0]
    assert r.predicate == "hold"
    assert r.args.get("subject") == "man"
    assert r.args.get("object") == "cup"


def test_srl_give_predicate():
    records = srl_to_logic("A woman hands a book to a man.", frame_index=2, time_sec=2.0)
    assert len(records) >= 1
    assert any(r.predicate == "give" for r in records)
    r = next(r for r in records if r.predicate == "give")
    assert r.args.get("recipient") == "man"


def test_srl_sit_predicate():
    records = srl_to_logic("The man sits on the couch.", frame_index=0, time_sec=0.0)
    assert len(records) >= 1
    assert any(r.predicate == "sit" for r in records)


def test_srl_opens_predicate():
    records = srl_to_logic("He opens the door.", frame_index=1, time_sec=1.0)
    assert len(records) >= 1
    r = records[0]
    assert r.predicate == "open"
    assert r.args.get("subject") == "he"
    assert r.args.get("object") == "door"


def test_srl_returns_predicate_records():
    records = srl_to_logic("A person holds a cup.", frame_index=0, time_sec=0.0)
    assert len(records) >= 1
    assert all(isinstance(r, PredicateRecord) for r in records)


def test_srl_lemmatizes_plural_objects():
    records = srl_to_logic("A man closes his eyes.", frame_index=0, time_sec=0.0)
    assert len(records) >= 1
    r = records[0]
    assert r.predicate == "close"
    assert r.args.get("object") == "eye"


def test_srl_lemmatizes_plural_objects_2():
    records = srl_to_logic("She holds the books.", frame_index=0, time_sec=0.0)
    assert len(records) >= 1
    r = records[0]
    assert r.predicate == "hold"
    assert r.args.get("object") == "book"


def test_srl_drink_predicate():
    records = srl_to_logic("A woman drinks water.", frame_index=0, time_sec=0.0)
    assert any(r.predicate == "drink" for r in records)


def test_srl_write_predicate():
    records = srl_to_logic("A boy writes in a notebook.", frame_index=0, time_sec=0.0)
    assert any(r.predicate == "write" for r in records)


def test_srl_wash_predicate():
    records = srl_to_logic("A man washes dishes.", frame_index=0, time_sec=0.0)
    assert any(r.predicate == "wash" for r in records)


def test_srl_normalizes_mug_to_cup():
    records = srl_to_logic("A man is holding a mug.", frame_index=0, time_sec=0.0)
    assert any(r.predicate == "hold" and r.args.get("object") == "cup" for r in records)


def test_srl_normalizes_small_orange_cup_to_cup():
    records = srl_to_logic(
        "A man holds a small orange cup.",
        frame_index=0,
        time_sec=1.0,
    )

    assert any(
        r.predicate == "hold" and r.args.get("object") == "cup"
        for r in records
    )
