from temolog.types import EventSpan, PredicateRecord


def merge_predicates_to_events(predicates: list[PredicateRecord]) -> list[EventSpan]:
    """Group consecutive frames with the same (predicate, args) into a single event.

    The pipeline produces one ``PredicateRecord`` per sampled frame. Adjacent
    frames of the same action (e.g. "hold" with the same subject and object)
    represent the *same* real-world event — they should be merged so they
    occupy a time window rather than appearing as isolated instants.

    Merging rules:
        Two PredicateRecords are merged iff they have the same predicate name,
        the args dicts are equal, and the frame_index values are adjacent
        (diff = 1).

    Returns:
        A chronologically sorted list of ``EventSpan`` objects. Input order
        is preserved by sorting on ``time_sec`` first.
    """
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

    # Don't forget the final run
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
