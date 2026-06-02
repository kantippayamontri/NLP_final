from temolog.types import PredicateRecord


VERB_MAP = {
    "hand": "give",
    "give": "give",
    "take": "take",
    "enter": "enter",
    "leave": "leave",
    "hold": "hold",
    "walk": "walk",
}


def dep_to_logic(doc, frame_index: int, time_sec: float) -> list[PredicateRecord]:
    records: list[PredicateRecord] = []
    for token in doc:
        lemma = token.lemma_.lower()
        if lemma not in VERB_MAP:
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
                elif prep in {"into", "in", "from", "toward", "towards"}:
                    location = pobj

        predicate = VERB_MAP[lemma]
        args = {"subject": subject} if subject else {}
        if predicate == "give":
            if direct_object:
                args["object"] = direct_object
            if recipient:
                args["recipient"] = recipient
        elif predicate in {"take", "hold"}:
            if direct_object:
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
                )
            )
    return records
