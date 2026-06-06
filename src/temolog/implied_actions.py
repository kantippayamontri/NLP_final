from temolog.normalization import normalize_object_text
from temolog.parsing import parse_text
from temolog.types import PredicateRecord


def extract_implied_predicates(
    text: str, frame_index: int, time_sec: float
) -> list[PredicateRecord]:
    lowered = text.lower()
    if "hand" not in lowered:
        return []

    doc = parse_text(lowered)
    hand_indices = [t.i for t in doc if t.lemma_.lower() in {"hand", "hands"}]
    if not hand_indices:
        return []

    records: list[PredicateRecord] = []
    for token in doc:
        if token.pos_ not in {"NOUN", "PROPN"}:
            continue
        lemma = token.lemma_.lower()
        obj = normalize_object_text(lemma)
        if obj is None:
            continue
        if obj in {"hand", "hands", "person", "man", "woman", "boy", "girl"}:
            continue
        if len(obj) <= 2:
            continue

        for hand_idx in hand_indices:
            if token.i < hand_idx and (hand_idx - token.i) <= 6:
                records.append(
                    PredicateRecord(
                        predicate="hold",
                        args={"subject": "person", "object": obj},
                        time_sec=time_sec,
                        frame_index=frame_index,
                        raw_predicate="implied:in_hand",
                        normalization_source="implied_rule",
                    )
                )
                return records

    return records
