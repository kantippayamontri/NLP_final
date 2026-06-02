import json
from pathlib import Path

from temolog.matcher import match_pattern
from temolog.query import parse_query
from temolog.types import EventSpan, MatchResult


def run_query_from_event_file(video_id: str, event_path: Path, query: str) -> MatchResult:
    payload = json.loads(event_path.read_text())
    events = [EventSpan(**item) for item in payload]
    pattern = parse_query(query)
    return match_pattern(video_id, events, pattern)
