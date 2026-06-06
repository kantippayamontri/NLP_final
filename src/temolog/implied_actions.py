from temolog.normalization import normalize_object_phrase, normalize_object_text
from temolog.parsing import parse_text
from temolog.types import PredicateRecord


def _extract_object_with_small_llm(text: str) -> str | None:
    """Optional future fallback for unresolved hand captions. Disabled in v1."""
    return None


def _object_phrase(token) -> str:
    modifiers = [
        left
        for left in token.lefts
        if left.dep_ in {"compound", "amod"}
    ]
    parts = sorted(modifiers + [token], key=lambda t: t.i)
    return " ".join(t.lemma_.lower() for t in parts)


def extract_implied_predicates(
    text: str, frame_index: int, time_sec: float,
    *, use_llm_fallback: bool = False,
) -> list[PredicateRecord]:
    lowered = text.lower()
    if "hand" not in lowered:
        return []

    doc = parse_text(lowered)
    hand_indices = [t.i for t in doc if t.lemma_.lower() in {"hand", "hands"}]
    if not hand_indices:
        return []

    in_before_hand = {}
    for hand_idx in hand_indices:
        for i in range(hand_idx - 1, max(hand_idx - 4, -1), -1):
            if doc[i].lemma_.lower() == "in":
                in_before_hand[hand_idx] = i
                break

    records: list[PredicateRecord] = []
    for hand_idx, in_idx in in_before_hand.items():
        for j in range(in_idx - 1, max(in_idx - 7, -1), -1):
            token = doc[j]
            if token.pos_ not in {"NOUN", "PROPN"}:
                continue
            if j > 0 and doc[j - 1].lemma_.lower() == "of":
                continue
            phrase = _object_phrase(token)
            obj = normalize_object_phrase(phrase)
            if obj is None:
                continue
            if obj in {"hand", "hands", "head", "person", "man", "woman", "boy", "girl"}:
                continue
            if len(obj) <= 2:
                continue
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

    if use_llm_fallback and "hand" in lowered:
        fb_obj_text = _extract_object_with_small_llm(lowered)
        if fb_obj_text is not None:
            obj = normalize_object_text(fb_obj_text)
            if obj and obj not in {"hand", "hands", "head", "person", "man", "woman", "boy", "girl"} and len(obj) > 2:
                return [
                    PredicateRecord(
                        predicate="hold",
                        args={"subject": "person", "object": obj},
                        time_sec=time_sec,
                        frame_index=frame_index,
                        raw_predicate="implied:llm_fallback",
                        normalization_source="llm_fallback",
                    )
                ]

    return records
