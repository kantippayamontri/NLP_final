from temolog.events import _normalize_subject
from temolog.logic import LOCATION_PREDICATES, OBJECT_PREDICATES, SUPPORTED_ACTIONS, VERB_MAP, dep_to_logic
from temolog.normalization import MANUAL_ALIASES, normalize_action_text
from temolog.parsing import parse_text
from temolog.types import QueryPattern

_OPEN_ENDED_PREFIXES = (
    "where",
    "what is",
    "what's",
    "what color",
    "describe",
    "which side",
    "what does",
    "who is near",
)

_DETAIL_PHRASES = {"in front of", "near", "next to", "beside", "behind", "on top of", "under"}


def _normalize_step(step: dict[str, object]) -> dict[str, object]:
    normalized = normalize_action_text(str(step["predicate"]))
    args = dict(step["args"])
    if "subject" in args:
        args["subject"] = _normalize_subject(args["subject"])
    return {
        "predicate": normalized["predicate"] or step["predicate"],
        "args": args,
    }


def _extract_fallback(doc, inherited_subject: str | None = None):
    for token in doc:
        lemma = token.lemma_.lower()
        if lemma not in SUPPORTED_ACTIONS:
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

        normalized = normalize_action_text(lemma)
        predicate = VERB_MAP.get(lemma, normalized["predicate"])
        if predicate is None:
            continue

        args: dict[str, str] = {"subject": subject} if subject else {}
        if predicate == "give":
            if direct_object:
                args["object"] = direct_object
            if recipient:
                args["recipient"] = recipient
        elif predicate in OBJECT_PREDICATES and direct_object:
            args["object"] = direct_object
        elif predicate in LOCATION_PREDICATES and location:
            args["location"] = location

        if inherited_subject and "subject" not in args:
            args["subject"] = inherited_subject
        return predicate, args
    return None, {}


def parse_query(text: str) -> tuple[QueryPattern, dict[str, object]]:
    lowered = text.lower()
    used_fallback = False
    if " then " in lowered or "and then" in lowered or "followed by" in lowered:
        if "followed by" in lowered:
            parts = lowered.split("followed by", maxsplit=1)
        elif "and then" in lowered:
            parts = lowered.split("and then", maxsplit=1)
        else:
            parts = lowered.split(" then ", maxsplit=1)

        first = dep_to_logic(parse_text(parts[0]), frame_index=0, time_sec=0.0)[0]
        second_records = dep_to_logic(parse_text(parts[1]), frame_index=1, time_sec=1.0)
        if second_records:
            second = second_records[0]
        else:
            used_fallback = True
            pred, args = _extract_fallback(parse_text(parts[1]), inherited_subject=first.args.get("subject"))
            second = type("obj", (object,), {"predicate": pred, "args": args})()

        pattern = QueryPattern(
            steps=[
                _normalize_step({"predicate": first.predicate, "args": first.args}),
                _normalize_step({"predicate": second.predicate, "args": second.args}),
            ],
            operator="THEN",
        )
        return pattern, {"used_fallback": used_fallback}

    single_records = dep_to_logic(parse_text(lowered), frame_index=0, time_sec=0.0)
    if single_records:
        single = single_records[0]
        step = _normalize_step({"predicate": single.predicate, "args": single.args})
    else:
        used_fallback = True
        pred, args = _extract_fallback(parse_text(lowered))
        step = {"predicate": pred, "args": args}
    pattern = QueryPattern(steps=[step], operator=None)
    return pattern, {"used_fallback": used_fallback}


def _count_resolved_steps(pattern: QueryPattern) -> int:
    return sum(1 for step in pattern.steps if step.get("predicate") is not None)


def analyze_query(text: str) -> tuple[QueryPattern, dict[str, object]]:
    pattern, parse_meta = parse_query(text)
    lowered = text.lower()
    used_fallback = parse_meta.get("used_fallback", False)
    def _is_action_token(token: str) -> bool:
        if token in SUPPORTED_ACTIONS or token in VERB_MAP or token in MANUAL_ALIASES:
            return True
        # crude stem check for common inflections
        for suffix in ("s", "es", "ing", "ed", "d"):
            if len(token) > len(suffix) and token.endswith(suffix):
                stem = token[: -len(suffix)]
                if stem in SUPPORTED_ACTIONS or stem in VERB_MAP or stem in MANUAL_ALIASES:
                    return True
        return False

    canonical_action_tokens = sum(1 for token in lowered.replace("?", "").split() if _is_action_token(token))
    meta = {
        "resolved_steps": _count_resolved_steps(pattern),
        "total_steps": len(pattern.steps),
        "used_fallback": used_fallback,
        "operator": pattern.operator,
        "has_detail_phrase": any(phrase in lowered for phrase in _DETAIL_PHRASES),
        "intent_is_open_ended": lowered.startswith(_OPEN_ENDED_PREFIXES),
        "canonical_action_tokens": canonical_action_tokens,
    }
    return pattern, meta
