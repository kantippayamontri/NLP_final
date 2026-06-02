from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class CaptionRecord:
    video_id: str
    frame_index: int
    time_sec: float
    text: str


@dataclass(slots=True)
class PredicateRecord:
    predicate: str
    args: dict[str, str]
    time_sec: float
    frame_index: int


@dataclass(slots=True)
class EventSpan:
    type: str
    args: dict[str, str]
    start_time: float
    end_time: float
    frame_start: int
    frame_end: int


@dataclass(slots=True)
class QueryPattern:
    steps: list[dict[str, Any]]
    operator: str | None


@dataclass(slots=True)
class MatchResult:
    video_id: str
    start_time: float
    end_time: float
    matched_events: list[EventSpan]
    explanation: str
    confidence: float
