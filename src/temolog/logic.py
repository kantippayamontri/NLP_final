from temolog.normalization import MANUAL_ALIASES, normalize_action_text, normalize_object_phrase
from temolog.types import PredicateRecord

# Map of surface lemma → canonical predicate name used throughout the system.
# This tiny inventory keeps the system deterministic and easy to debug.
VERB_MAP = {
    "hand": "give",
    "give": "give",
    "take": "take",
    "enter": "enter",
    "leave": "leave",
    "hold": "hold",
    "walk": "walk",
    "open": "open",
    "close": "close",
    "sit": "sit",
    "stand": "stand",
    "put": "put",
    "watch": "watch",
    "eat": "eat",
    "drink": "drink",
    "throw": "throw",
    "carry": "carry",
    "write": "write",
    "read": "read",
    "wash": "wash",
    "clean": "clean",
    "play": "play",
    "draw": "draw",
}

OBJECT_PREDICATES = {
    "take", "hold", "put", "open", "close", "watch", "eat", "drink",
    "throw", "carry", "write", "read", "wash", "clean", "play", "draw",
}
LOCATION_PREDICATES = {"enter", "leave", "walk"}
SUPPORTED_ACTIONS = set(VERB_MAP) | set(MANUAL_ALIASES)


def _extended_dobj_text(dobj) -> str:
    mods = [t for t in dobj.lefts if t.dep_ in {"amod", "compound"}]
    if not mods:
        return dobj.lemma_.lower()
    mods.sort(key=lambda t: t.i)
    return " ".join(t.lemma_.lower() for t in mods + [dobj])


def dep_to_logic(doc, frame_index: int, time_sec: float) -> list[PredicateRecord]:
    records: list[PredicateRecord] = []
    for token in doc:
        lemma = token.lemma_.lower()
        if lemma not in SUPPORTED_ACTIONS:
            if token.pos_ == "VERB":
                normalized = normalize_action_text(lemma, threshold=0.40)
                if normalized["predicate"]:
                    lemma = normalized["predicate"]
                else:
                    continue
            else:
                continue

        subject = None
        direct_object = None
        recipient = None
        location = None
        for child in token.children:
            if child.dep_ in {"nsubj", "nsubjpass"}:
                subject = child.lemma_.lower()
            elif child.dep_ in {"dobj", "obj"}:
                direct_object = _extended_dobj_text(child)
            elif child.dep_ == "prep":
                prep = child.lemma_.lower()
                pobj = next((grand.lemma_.lower() for grand in child.children if grand.dep_ == "pobj"), None)
                if prep == "to":
                    recipient = pobj
                elif prep in {"into", "in", "from", "toward", "towards", "at"}:
                    location = pobj

        if subject is None and token.dep_ in {"acl", "xcomp"} and token.head.pos_ in {"NOUN", "PROPN"}:
            subject = token.head.lemma_.lower()

        normalized = normalize_action_text(lemma, threshold=0.40)
        predicate = VERB_MAP.get(lemma, normalized["predicate"])
        if predicate is None:
            continue

        args = {"subject": subject} if subject else {}
        if predicate == "give":
            if direct_object:
                args["object"] = normalize_object_phrase(direct_object) or direct_object
            if recipient:
                args["recipient"] = recipient
        elif predicate in OBJECT_PREDICATES and direct_object:
            args["object"] = normalize_object_phrase(direct_object) or direct_object
        elif predicate in LOCATION_PREDICATES and location:
            args["location"] = location

        if args.get("subject"):
            records.append(
                PredicateRecord(
                    predicate=predicate,
                    args=args,
                    time_sec=time_sec,
                    frame_index=frame_index,
                    raw_predicate=lemma,
                    normalization_source=str(normalized["source"]),
                )
            )
    return records


def extract_predicates(
    text: str,
    frame_index: int,
    time_sec: float,
    method: str = "dep",
) -> list[PredicateRecord]:
    """Dispatch to dep-tree or SRL predicate extractor.

    Args:
        text:        caption string
        frame_index: frame position
        time_sec:    timestamp
        method:      "dep" (spaCy dependency tree) or "srl" (AllenNLP SRL)

    Returns:
        list of PredicateRecord
    """
    from temolog.parsing import parse_text

    if method == "dep":
        doc = parse_text(text)
        records = dep_to_logic(doc, frame_index=frame_index, time_sec=time_sec)
    elif method == "srl":
        from temolog.srl import srl_to_logic
        records = srl_to_logic(text, frame_index=frame_index, time_sec=time_sec)
    else:
        raise ValueError(f"Unknown method '{method}'. Use 'dep' or 'srl'.")

    from temolog.implied_actions import extract_implied_predicates
    implied = extract_implied_predicates(text, frame_index, time_sec)
    return _dedupe_predicates(records + implied)


def _dedupe_predicates(records: list[PredicateRecord]) -> list[PredicateRecord]:
    seen = set()
    deduped: list[PredicateRecord] = []
    for record in records:
        key = (record.predicate, tuple(sorted(record.args.items())), record.frame_index, record.time_sec)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(record)
    return deduped
