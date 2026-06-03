from pathlib import Path

from temolog.charades import _LABEL_CACHE, load_charades_actions, map_charades_label


def test_map_charades_label_auto_maps_known_action():
    mapped = map_charades_label("Holding a bag")

    # "Holding a bag" maps to "hold" via SBERT embedding
    assert mapped["predicate"] == "hold"
    assert "args" in mapped


def test_map_charades_label_auto_maps_unknown_action():
    mapped = map_charades_label("A person is throwing a ball")

    # "throwing" maps to "throw" via SBERT embedding
    assert mapped["predicate"] == "throw"
    assert "args" in mapped


def test_map_charades_label_caches_mapping():
    _LABEL_CACHE.clear()
    result1 = map_charades_label("A person is throwing a ball")
    result2 = map_charades_label("A person is throwing a ball")

    assert result1["predicate"] == result2["predicate"]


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
