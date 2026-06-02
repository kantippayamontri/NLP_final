import csv
from pathlib import Path

from temolog.types import CharadesActionSpan

CHARADES_LABEL_MAP = {
    "Holding a bag": ("hold", {"subject": "person", "object": "bag"}),
    "Taking a bag from somewhere": ("take", {"subject": "person", "object": "bag"}),
    "Walking through a doorway": ("walk", {"subject": "person"}),
    "Opening a refrigerator": ("open", {"subject": "person", "object": "refrigerator"}),
    "Closing a refrigerator": ("close", {"subject": "person", "object": "refrigerator"}),
}


def load_charades_class_labels(classes_path: Path) -> dict[str, str]:
    labels: dict[str, str] = {}
    for line in classes_path.read_text().splitlines():
        if not line.strip():
            continue
        class_id, label = line.split(" ", maxsplit=1)
        labels[class_id] = label.strip()
    return labels


def map_charades_label(label: str) -> dict[str, object]:
    predicate, args = CHARADES_LABEL_MAP.get(label, (None, {"subject": "person"}))
    return {"predicate": predicate, "args": args}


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