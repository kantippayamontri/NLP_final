import csv
from pathlib import Path

from temolog.normalization import normalize_action_text
from temolog.types import CharadesActionSpan


def load_charades_class_labels(classes_path: Path) -> dict[str, str]:
    labels: dict[str, str] = {}
    for line in classes_path.read_text().splitlines():
        if not line.strip():
            continue
        class_id, label = line.split(" ", maxsplit=1)
        labels[class_id] = label.strip()
    return labels


_LABEL_CACHE: dict[str, dict[str, object]] = {}


def map_charades_label(label: str) -> dict[str, object]:
    """Map a Charades label string to a canonical predicate using SBERT embedding.

    Results are cached per label to avoid recomputing embeddings.
    """
    if label not in _LABEL_CACHE:
        result = normalize_action_text(label)
        pred = result["predicate"]
        _LABEL_CACHE[label] = {"predicate": pred, "args": {"subject": "person"}}

    return _LABEL_CACHE[label]


def _parse_actions_field(actions: str) -> list[tuple[str, float, float]]:
    if not actions:
        return []
    spans: list[tuple[str, float, float]] = []
    for chunk in actions.split(";"):
        class_id, start_time, end_time = chunk.split()
        spans.append((class_id, float(start_time), float(end_time)))
    return spans


def load_charades_actions(csv_path: Path, classes_path: Path) -> list[CharadesActionSpan]:
    class_labels = load_charades_class_labels(classes_path)
    spans: list[CharadesActionSpan] = []

    with csv_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            for class_id, start_time, end_time in _parse_actions_field(row.get("actions", "")):
                label = class_labels[class_id]
                mapped = map_charades_label(label)
                spans.append(
                    CharadesActionSpan(
                        video_id=row["id"],
                        class_id=class_id,
                        label=label,
                        start_time=start_time,
                        end_time=end_time,
                        predicate=mapped["predicate"],
                        args=dict(mapped["args"]),
                    )
                )
    return spans