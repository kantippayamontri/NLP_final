from dataclasses import dataclass, field

from temolog.normalization import CANONICAL_PREDICATES, MANUAL_ALIASES
from temolog.types import EventSpan

_DEFAULT_MERGE_GAP = 1.0

from backend.app.config import (
    DEFAULT_MIN_EVENT_DURATION,
)
from backend.app.schemas import TimelineAction

CANONICAL_ACTIONS: set[str] = set(CANONICAL_PREDICATES.keys())

DEMO_PRIORITY_ACTIONS: set[str] = {
    "draw", "write", "drink", "eat", "wash", "clean", "cook",
    "walk", "sit", "stand", "enter", "leave",
    "open", "close", "put", "take",
}

LOW_PRIORITY_ACTIONS: set[str] = {"hold", "carry", "watch", "read", "play", "throw", "give"}


@dataclass
class ActivityBlock:
    activity_type: str
    start: float
    end: float
    events: list[EventSpan] = field(default_factory=list)
    merged: bool = False


def canonical_activity_type(predicate: str) -> str | None:
    lowered = predicate.lower().strip()
    canonical = MANUAL_ALIASES.get(lowered, lowered)
    if canonical in CANONICAL_ACTIONS:
        return canonical
    if lowered in CANONICAL_ACTIONS:
        return lowered
    return None


def _build_blocks(events: list[EventSpan], *, merge_gap: float = _DEFAULT_MERGE_GAP) -> list[ActivityBlock]:
    by_type: dict[str, list[EventSpan]] = {}
    for ev in events:
        act_type = canonical_activity_type(ev.type)
        if act_type is None:
            continue
        by_type.setdefault(act_type, []).append(ev)

    blocks: list[ActivityBlock] = []
    for act_type, evs in sorted(by_type.items()):
        evs.sort(key=lambda e: e.start_time)
        current: list[EventSpan] = [evs[0]]
        current_end = evs[0].end_time
        for ev in evs[1:]:
            if ev.start_time <= current_end + merge_gap:
                current.append(ev)
                current_end = max(current_end, ev.end_time)
            else:
                blocks.append(ActivityBlock(
                    activity_type=act_type,
                    start=current[0].start_time,
                    end=current_end,
                    events=list(current),
                    merged=len(current) > 1,
                ))
                current = [ev]
                current_end = ev.end_time
        if current:
            blocks.append(ActivityBlock(
                activity_type=act_type,
                start=current[0].start_time,
                end=current_end,
                events=list(current),
                merged=len(current) > 1,
            ))

    return blocks


def _block_to_timeline_action(block: ActivityBlock, idx: int) -> TimelineAction:
    if not block.events:
        ev_type = block.activity_type
        ev_args: dict[str, str] = {}
    else:
        ev_type = block.events[0].type
        ev_args = dict(block.events[0].args) if block.events[0].args else {}

    raw_event_count = len(block.events)
    dur = round(block.end - block.start, 1)
    confidence = round(min(1.0, max(0.5, 1.0 / (1.0 + dur * 0.03))), 2)

    unique_objects = sorted({
        ev.args.get("object", "")
        for ev in block.events
        if ev.args and ev.args.get("object", "").strip()
    })
    evidence_lines: list[str] = []
    if raw_event_count > 1:
        evidence_lines.append(f"Merged from {raw_event_count} raw parser events")
    for ev in block.events:
        args_str = ", ".join(f"{k}={v}" for k, v in sorted(ev.args.items()))
        evidence_lines.append(
            f"Raw: {ev.type}({args_str}), {ev.start_time:.1f}-{ev.end_time:.1f}s"
        )

    return TimelineAction(
        id=f"{block.activity_type}-{idx:03d}-{block.start:.1f}",
        name=block.activity_type,
        activity_type=block.activity_type,
        predicate=ev_type,
        args=ev_args,
        start=round(block.start, 1),
        end=round(block.end, 1),
        confidence=confidence,
        evidence=evidence_lines,
        raw_event_count=raw_event_count,
        verified=False,
    )


def _sort_key(ta: TimelineAction) -> tuple[int, float]:
    act = ta.activity_type
    if act in DEMO_PRIORITY_ACTIONS:
        priority = 0
    elif act in LOW_PRIORITY_ACTIONS:
        priority = 2
    else:
        priority = 1
    dur = ta.end - ta.start
    return (priority, -dur)


def build_activity_timeline(
    events: list[EventSpan],
    *,
    merge_gap: float = _DEFAULT_MERGE_GAP,
    max_actions: int = 8,
    min_total_duration: float = DEFAULT_MIN_EVENT_DURATION,
) -> list[TimelineAction]:
    if not events:
        return []

    blocks = _build_blocks(events, merge_gap=merge_gap)
    actions = [_block_to_timeline_action(b, i) for i, b in enumerate(blocks)]
    actions = [a for a in actions if (a.end - a.start) >= min_total_duration]
    actions.sort(key=_sort_key)

    seen: set[str] = set()
    capped: list[TimelineAction] = []
    for a in actions:
        if a.activity_type not in seen:
            seen.add(a.activity_type)
            capped.append(a)
        elif len(capped) < max_actions:
            capped.append(a)
    return capped
