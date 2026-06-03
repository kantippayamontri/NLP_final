from temolog.types import EventSpan, PredicateRecord

def merge_predicates_to_events(predicates: list[PredicateRecord]) -> list[EventSpan]:
    """Merge consecutive predicates with identical action+args into EventSpan windows.

    The predicates are sorted by time.  Two predicates that are next to each
    other in this sorted list and share the same ``predicate`` and ``args``
    are considered part of the same continuous action, regardless of the
    actual time gap between them (the gap is a function of the sampling FPS).
    """
    if not predicates:
        return []

    ordered = sorted(predicates, key=lambda item: item.time_sec)
    # # inside `merge_predicates_to_events` immediately after `ordered = ...`
    # for i, rec in enumerate(ordered):
    #     print(f"{i:03d} {rec.time_sec:.2f}s frame={rec.frame_index} "
    #         f"pred={rec.predicate} args={rec.args} raw={rec.raw_predicate} "
    #         f"norm={rec.normalization_source}")
    # exit()

    events: list[EventSpan] = []
    current = ordered[0]
    start_time = current.time_sec
    start_frame = current.frame_index

    for record in ordered[1:]:
        same_predicate = record.predicate == current.predicate
        same_args = record.args == current.args

        if same_predicate and same_args:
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
