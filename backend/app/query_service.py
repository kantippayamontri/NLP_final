from pathlib import Path

from scripts.run_query import run_auto_route

from backend.app.config import (
    DEFAULT_GAP_THRESHOLD,
    DEFAULT_METHOD,
    DEFAULT_MIN_EVENT_DURATION,
    DEFAULT_MODEL,
)
from backend.app.demo_store import get_demo_events, get_timeline, _load_captions
from backend.app.schemas import QueryRequest, QueryResponse

_ACTIVITY_SUMMARY_KEYWORDS = [
    "how many", "list all", "all activities", "what activities",
    "activities happen", "activities occur", "activity happen",
]


def is_activity_summary_query(query: str) -> bool:
    q = query.lower().strip()
    return any(kw in q for kw in _ACTIVITY_SUMMARY_KEYWORDS)


def answer_activity_summary(video_id: str) -> QueryResponse:
    timeline = get_timeline(video_id)
    actions = [a for a in timeline.actions if a.recheck_status != "rejected"]
    rejected_count = len(timeline.actions) - len(actions)

    if not actions:
        return QueryResponse(
            route="activity_summary",
            answer=None,
            explanation="No verified activities were detected in this video.",
            confidence=0.0,
            evidence=[],
            jump_time=None,
        )

    by_type: dict[str, list] = {}
    for a in actions:
        by_type.setdefault(a.activity_type or a.predicate, []).append(a)

    unique_types = sorted(by_type.keys())
    lines = []
    evidence: list[str] = []
    for i, act_type in enumerate(unique_types):
        blocks = by_type[act_type]
        total_raw = sum(b.raw_event_count for b in blocks)
        time_ranges = ", ".join(f"{b.start:.1f}-{b.end:.1f}s" for b in blocks)
        recheck_info = ""
        recheck_statuses = {b.recheck_status for b in blocks}
        if recheck_statuses == {"verified"}:
            recheck_info = " [verified]"
        elif "uncertain" in recheck_statuses:
            recheck_info = " [uncertain]"
        lines.append(f"{i + 1}. {act_type}: {time_ranges} ({total_raw} raw events){recheck_info}")
        for b in blocks:
            for ev_line in b.evidence:
                evidence.append(f"[{act_type}] {ev_line}")

    answer_text = (
        f"{len(unique_types)} activity types were detected:\n"
        + "\n".join(lines)
    )
    total_events = sum(b.raw_event_count for b in actions)
    explanation = f"Timeline aggregator. {len(unique_types)} activity types from {total_events} raw parser events."
    if rejected_count:
        explanation += f" {rejected_count} actions rejected by confidence check."

    return QueryResponse(
        route="activity_summary",
        answer=[answer_text],
        explanation=explanation,
        confidence=0.95,
        evidence=evidence,
        jump_time=actions[0].start if actions else None,
    )


def run_demo_query(video_id: str, query: str) -> QueryResponse:
    if is_activity_summary_query(query):
        return answer_activity_summary(video_id)

    captions = _load_captions(video_id)
    events = get_demo_events(video_id)

    video_path = None
    test_videos_dir = Path(__file__).resolve().parents[2] / "test_nlp_project" / "videos"
    candidate = test_videos_dir / f"{video_id}.mp4"
    if candidate.exists():
        video_path = candidate

    result = run_auto_route(
        video_id=video_id,
        captions=captions,
        query=query,
        model=DEFAULT_MODEL,
        method=DEFAULT_METHOD,
        gap_threshold=DEFAULT_GAP_THRESHOLD,
        min_event_duration=DEFAULT_MIN_EVENT_DURATION,
        video_path=video_path,
        use_vision_fallback=video_path is not None,
    )

    jump_time = None
    if isinstance(result.answer, list) and result.answer:
        import re
        m = re.search(r"(\d+\.?\d*)", result.answer[0])
        if m:
            jump_time = float(m.group(1))

    return QueryResponse(
        route=result.route,
        answer=result.answer,
        explanation=result.explanation,
        confidence=result.confidence,
        evidence=[str(e) for e in result.evidence],
        jump_time=jump_time,
    )
