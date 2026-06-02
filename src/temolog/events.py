from temolog.types import EventSpan, PredicateRecord


def merge_predicates_to_events(predicates: list[PredicateRecord]) -> list[EventSpan]:
    if not predicates:
        return []

    ordered = sorted(predicates, key=lambda item: item.time_sec)
    events: list[EventSpan] = []
    current = ordered[0]
    start_time = current.time_sec
    start_frame = current.frame_index

    for record in ordered[1:]:
        same_predicate = record.predicate == current.predicate
        same_args = record.args == current.args
        adjacent = record.frame_index == current.frame_index + 1

        if same_predicate and same_args and adjacent:
            current = record
            continue

        events.append(
            EventSpan(
                type=current.predicate,
                args=current.args,
                start_time=start_time,
                end_time=current.time_sec,
                frame_start=start_frame,
                frame_end=current.frame_index,
            )
        )
        current = record
        start_time = record.time_sec
        start_frame = record.frame_index

    events.append(
        EventSpan(
            type=current.predicate,
            args=current.args,
            start_time=start_time,
            end_time=current.time_sec,
            frame_start=start_frame,
            frame_end=current.frame_index,
        )
    )
    return events
