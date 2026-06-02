from temolog.types import PredicateRecord

# ---------------------------------------------------------------------------
# Core rule-based layer — the heart of TempoLog's NLP contribution.
#
# ``dep_to_logic()`` walks the dependency tree of a spaCy-parsed caption and
# extracts structured ``PredicateRecord`` facts using a small, hand-crafted
# rule library.  This is *not* a learned model — every rule is inspectable.
# ---------------------------------------------------------------------------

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
}


def dep_to_logic(doc, frame_index: int, time_sec: float) -> list[PredicateRecord]:
    """Convert a spaCy-parsed sentence into zero or more structured facts.

    For every verb token whose lemma appears in ``VERB_MAP``, the function
    examines the token's children using universal dependency labels:

        ``nsubj`` / ``nsubjpass`` → subject       (e.g. "man")
        ``dobj`` / ``obj``           → direct object (e.g. "bag")
        ``prep`` → ``pobj``          → recipient ("to") or location ("into" / "in" / "from")

    Each recognised verb-argument pattern becomes one ``PredicateRecord``,
    tagged with the frame index and timestamp it came from.

    Parameters:
        doc:         a spaCy ``Doc`` (the result of ``parse_text()``).
        frame_index: frame position in the video.
        time_sec:    elapsed seconds since video start.

    Returns:
        A list of ``PredicateRecord`` — one per matched verb in the sentence.
        An empty list if no known verb is found.
    """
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

        # Only emit records that have at minimum a subject.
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
