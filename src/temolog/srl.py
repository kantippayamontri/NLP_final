from __future__ import annotations

from temolog.logic import LOCATION_PREDICATES, OBJECT_PREDICATES
from temolog.normalization import normalize_action_text, normalize_object_phrase
from temolog.parsing import parse_text
from temolog.types import PredicateRecord

_PIPE = None


def _load_srl_pipeline():
    global _PIPE
    if _PIPE is None:
        from transformers import pipeline
        _PIPE = pipeline(
            "token-classification",
            model="dannashao/bert-base-uncased-finetuned-advanced-srl_arg",
            aggregation_strategy="simple",
        )
    return _PIPE


def _lemmatize(word: str, doc) -> str:
    for token in doc:
        if token.lower_ == word:
            return token.lemma_.lower()
    return word


def _build_marked_text(doc, verb_idx: int) -> str:
    toks = [t.text_with_ws for t in doc]
    toks.insert(verb_idx, "[V] ")
    return "".join(toks).strip()


def srl_to_logic(text: str, frame_index: int, time_sec: float) -> list[PredicateRecord]:
    doc = parse_text(text)
    pipe = _load_srl_pipeline()
    records: list[PredicateRecord] = []

    for token in doc:
        if token.pos_ != "VERB":
            continue

        verb_lemma = token.lemma_.lower()
        verb_idx = token.i
        marked_text = _build_marked_text(doc, verb_idx)

        output = pipe(marked_text)

        spans: dict[str, list[str]] = {}
        for ent in output:
            group = ent["entity_group"]
            word = ent["word"].lower().replace("##", "")
            word = word.replace("[v]", "").strip()
            if not word:
                continue
            spans.setdefault(group, []).append(word)

        subject = " ".join(_lemmatize(w, doc) for w in spans.get("ARG0", [])).strip() or None
        obj = " ".join(_lemmatize(w, doc) for w in spans.get("ARG1", [])).strip() or None
        # PropBank convention: intransitive verbs label sole argument as ARG1
        if subject is None and obj is not None:
            subject = obj
            obj = None
        location = (
            " ".join(_lemmatize(w, doc) for w in spans.get("ARGM-LOC", [])).strip()
            or " ".join(_lemmatize(w, doc) for w in spans.get("ARG2", [])).strip()
            or None
        )
        recipient = " ".join(_lemmatize(w, doc) for w in spans.get("ARG2", [])).strip() or None
        if "to" not in text.lower():
            recipient = None

        normalized = normalize_action_text(verb_lemma, threshold=0.40)
        predicate = normalized.get("predicate")
        if predicate is None or subject is None:
            continue

        args: dict[str, str] = {"subject": subject}
        if predicate == "give":
            if obj:
                args["object"] = normalize_object_phrase(obj) or obj
            if recipient:
                args["recipient"] = recipient
        elif predicate in OBJECT_PREDICATES and obj:
            args["object"] = normalize_object_phrase(obj) or obj
        elif predicate in LOCATION_PREDICATES and location:
            args["location"] = location

        records.append(
            PredicateRecord(
                predicate=predicate,
                args=args,
                time_sec=time_sec,
                frame_index=frame_index,
                raw_predicate=verb_lemma,
                normalization_source=str(normalized.get("source", "unmapped")),
            )
        )

    return records
