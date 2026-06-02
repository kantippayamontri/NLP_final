from temolog.types import CharadesActionSpan, EventSpan


def _overlaps(event: EventSpan, annotation: CharadesActionSpan) -> bool:
    return event.start_time <= annotation.end_time and annotation.start_time <= event.end_time


def score_charades_alignment(
    events: list[EventSpan],
    annotations: list[CharadesActionSpan],
) -> dict[str, int]:
    matched = 0
    for annotation in annotations:
        for event in events:
            if annotation.predicate is None:
                continue
            if event.type != annotation.predicate:
                continue
            if _overlaps(event, annotation):
                matched += 1
                break
    return {"matched": matched, "total_annotations": len(annotations)}