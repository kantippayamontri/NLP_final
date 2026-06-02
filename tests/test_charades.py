from pathlib import Path

from temolog.charades import load_charades_actions, map_charades_label


def test_map_charades_label_returns_canonical_predicate_and_object():
    mapped = map_charades_label("Holding a bag")

    assert mapped["predicate"] == "hold"
    assert mapped["args"] == {"subject": "person", "object": "bag"}


def test_load_charades_actions_expands_csv_rows_into_spans(tmp_path: Path):
    classes_path = tmp_path / "Charades_v1_classes.txt"
    csv_path = tmp_path / "Charades_v1_train.csv"
    classes_path.write_text("c092 Holding a bag\nc147 Walking through a doorway\n")
    csv_path.write_text(
        "id,actions,length\n"
        '46GP8,"c092 11.90 21.20;c147 0.00 12.60",30.0\n'
    )

    spans = load_charades_actions(csv_path, classes_path)

    assert len(spans) == 2
    assert spans[0].video_id == "46GP8"
    assert spans[0].predicate == "hold"
    assert spans[1].predicate == "walk"