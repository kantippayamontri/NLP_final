from temolog.normalization import MANUAL_ALIASES, normalize_action_text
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
    "drink": "eat",
    "throw": "throw",
    "carry": "carry",
}

SUPPORTED_ACTIONS = set(VERB_MAP) | set(MANUAL_ALIASES)


def dep_to_logic(doc, frame_index: int, time_sec: float) -> list[PredicateRecord]:
    records: list[PredicateRecord] = []
    for token in doc:
        lemma = token.lemma_.lower()
        if lemma not in SUPPORTED_ACTIONS:
            if token.pos_ == "VERB":
                normalized = normalize_action_text(lemma)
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
                direct_object = child.lemma_.lower()
            elif child.dep_ == "prep":
                prep = child.lemma_.lower()
                pobj = next((grand.lemma_.lower() for grand in child.children if grand.dep_ == "pobj"), None)
                if prep == "to":
                    recipient = pobj
                elif prep in {"into", "in", "from", "toward", "towards", "at"}:
                    location = pobj

        if subject is None and token.dep_ in {"acl", "xcomp"} and token.head.pos_ in {"NOUN", "PROPN"}:
            subject = token.head.lemma_.lower()

        normalized = normalize_action_text(lemma)
        predicate = VERB_MAP.get(lemma, normalized["predicate"])
        if predicate is None:
            continue

        args = {"subject": subject} if subject else {}
        if predicate == "give":
            if direct_object:
                args["object"] = direct_object
            if recipient:
                args["recipient"] = recipient
        elif predicate in {"take", "hold", "put", "open", "close", "watch", "eat", "throw", "carry"} and direct_object:
            args["object"] = direct_object
        elif predicate in {"enter", "leave", "walk"} and location:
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