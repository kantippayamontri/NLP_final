from collections import defaultdict

from temolog.types import EventSpan, PredicateRecord


_HUMAN_SUBJECTS = frozenset({
    "he", "she", "they", "it",
    "man", "men", "woman", "women", "boy", "girl",
    "person", "people", "child", "kid", "student",
    "teacher", "figure", "someone", "somebody",
})


def _normalize_subject(subject: str) -> str:
    return "person" if subject.lower() in _HUMAN_SUBJECTS else subject


def _key(pred: PredicateRecord) -> tuple[str, frozenset]:
    normalized = {
        k: (_normalize_subject(v) if k == "subject" else v)
        for k, v in pred.args.items()
    }
    return (pred.predicate, frozenset(normalized.items()))


def merge_predicates_to_events(
    predicates: list[PredicateRecord],
    gap_threshold: float = 0.6,
) -> list[EventSpan]:
    """Merge predicates with identical action+args into EventSpan windows.

    Predicates are grouped by (predicate, args) first, so interleaved
    multi-sentence captions from Florence-2 merge correctly.  Subjects are
    normalized to "person" so that "boy"/"man"/"he" all merge together.
    Within each group, consecutive records within *gap_threshold* seconds
    are considered the same continuous event.
    """
    if not predicates:
        return []

    groups: dict[tuple, list[PredicateRecord]] = defaultdict(list)
    for rec in predicates:
        groups[_key(rec)].append(rec)

    events: list[EventSpan] = []

    for group in groups.values():
        group.sort(key=lambda r: r.time_sec)
        start_time = group[0].time_sec
        start_frame = group[0].frame_index
        prev = group[0]
        normalized_args = {
            k: (_normalize_subject(v) if k == "subject" else v)
            for k, v in group[0].args.items()
        }

        for rec in group[1:]:
            if rec.time_sec - prev.time_sec <= gap_threshold:
                prev = rec
                continue

            events.append(
                EventSpan(
                    type=prev.predicate,
                    args=normalized_args,
                    start_time=start_time,
                    end_time=prev.time_sec,
                    frame_start=start_frame,
                    frame_end=prev.frame_index,
                )
            )
            start_time = rec.time_sec
            start_frame = rec.frame_index
            prev = rec

        events.append(
            EventSpan(
                type=prev.predicate,
                args=normalized_args,
                start_time=start_time,
                end_time=prev.time_sec,
                frame_start=start_frame,
                frame_end=prev.frame_index,
            )
        )

    events.sort(key=lambda e: e.start_time)
    return events


def filter_short_events(
    events: list[EventSpan],
    min_duration: float = 0.4,
) -> list[EventSpan]:
    return [e for e in events if e.end_time - e.start_time >= min_duration]
