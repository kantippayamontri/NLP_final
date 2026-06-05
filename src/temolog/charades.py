import csv
from pathlib import Path

from temolog.normalization import normalize_action_text
from temolog.parsing import parse_text
from temolog.types import CharadesActionSpan


def load_charades_class_labels(classes_path: Path) -> dict[str, str]:
    labels: dict[str, str] = {}
    for line in classes_path.read_text().splitlines():
        if not line.strip():
            continue
        class_id, label = line.split(" ", maxsplit=1)
        labels[class_id] = label.strip()
    return labels


def _extract_main_verb(label: str) -> str | None:
    """Extract the main action gerund/verb from a Charades label.

    Returns the spaCy lemma, collapsing gerunds and inflections
    to the base form. Skips auxiliary verbs (e.g. "is", "was").

    Examples:
        "Walking through a doorway"    -> "walk"
        "A person is throwing a ball"  -> "throw"
        "Someone is laughing"          -> "laugh"
    """
    doc = parse_text(label)
    for token in doc:
        if token.tag_ in {"VBG", "VB", "VBP", "VBD", "VBN", "VBZ"} and token.dep_ != "aux":
            return token.lemma_.lower()
    return None


_LABEL_CACHE: dict[str, dict[str, object]] = {}


def map_charades_label(label: str) -> dict[str, object]:
    """Map a Charades label string to a canonical predicate using SBERT embedding.

    Strategy:
    1. Extract the main verb from the label via spaCy.
    2. If a verb is found, map just the verb through ``normalize_action_text``.
    3. Fall back to mapping the full label phrase.

    Results are cached per label to avoid recomputing embeddings.
    """
    if label not in _LABEL_CACHE:
        verb = _extract_main_verb(label)
        search_text = verb if verb else label
        result = normalize_action_text(search_text)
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