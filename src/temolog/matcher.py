from temolog.types import EventSpan, MatchResult, QueryPattern


def _args_match(event_args: dict[str, str], query_args: dict[str, str]) -> bool:
    return all(event_args.get(key) == value for key, value in query_args.items())


def match_pattern(video_id: str, events: list[EventSpan], pattern: QueryPattern) -> MatchResult:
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
