from temolog.types import EventSpan, MatchResult, QueryPattern


_GENERIC_SUBJECTS = {"he", "she", "they", "someone", "somebody", "a person", "the person", "the man", "the woman", "a man", "a woman"}


def _args_match(event_args: dict[str, str], query_args: dict[str, str]) -> bool:
    """Check whether an event satisfies a query step's argument requirements.

    All keys present in ``query_args`` must exist in ``event_args`` with the
    same value, *except* generic pronouns ("he", "she", "someone", …) which
    match any subject.  Extra keys in ``event_args`` are ignored.
    """
    for key, value in query_args.items():
        if key == "subject" and value in _GENERIC_SUBJECTS:
            continue
        if event_args.get(key) != value:
            return False
    return True


def match_pattern(video_id: str, events: list[EventSpan], pattern: QueryPattern) -> MatchResult:
    """Symbolically match a parsed query against a list of video events.

    The matcher works in two modes:

    **Single-event match** (``pattern.operator is None``):
        Finds the *first* event whose type and args satisfy the query step.
        No temporal constraint is enforced beyond the event's own boundaries.

    **THEN match** (``pattern.operator == "THEN"``):
        Finds a pair of events where the first event matches step 1, the
        second matches step 2, and the second event's ``start_time`` is
        strictly after the first event's ``end_time``.  The returned window
        spans from the first event's start to the second's end.

    Returns:
        A ``MatchResult`` with the matched video segment, the involved events,
        a human-readable explanation string, and confidence=1.0.

    Raises:
        ValueError: if no event sequence satisfies the pattern.
    """
    if pattern.operator is None:
        step = pattern.steps[0]
        for event in events:
            if event.type == step["predicate"] and _args_match(event.args, step["args"]):
                return MatchResult(
                    video_id=video_id,
                    start_time=event.start_time,
                    end_time=event.end_time,
                    matched_events=[event],
                    explanation=f"Matched {event.type} at {event.start_time:.1f}-{event.end_time:.1f}s",
                    confidence=1.0,
                )
        raise ValueError("No match found")

    first_step, second_step = pattern.steps
    for first in events:
        if first.type != first_step["predicate"] or not _args_match(first.args, first_step["args"]):
            continue
        for second in events:
            if second.start_time < first.end_time:
                continue
            if second.type != second_step["predicate"] or not _args_match(second.args, second_step["args"]):
                continue
            return MatchResult(
                video_id=video_id,
                start_time=first.start_time,
                end_time=second.end_time,
                matched_events=[first, second],
                explanation=(
                    f"Matched {first.type} at {first.start_time:.1f}-{first.end_time:.1f}s "
                    f"then {second.type} at {second.start_time:.1f}-{second.end_time:.1f}s"
                ),
                confidence=1.0,
            )
    raise ValueError("No match found")
