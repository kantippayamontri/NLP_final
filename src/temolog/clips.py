import json
from pathlib import Path

from temolog.matcher import match_pattern
from temolog.query import parse_query
from temolog.types import EventSpan, MatchResult


def run_query_from_event_file(video_id: str, event_path: Path, query: str) -> list[MatchResult]:
    """Load pre-computed events from JSON, parse a natural-language query,
    and run the symbolic matcher — all in one call.

    This is the convenience function used by the end-to-end pipeline test
    and by any higher-level orchestration script that already has event
    files on disk (e.g. from ``merge_predicates_to_events`` + JSON dump).

    Parameters:
        video_id:   label to embed in the MatchResult.
        event_path: path to a JSON file containing a list of ``EventSpan`` dicts.
        query:      natural-language query string (supports "then", "and then",
                    "followed by" for multi-step queries).

    Returns:
        ``list[MatchResult]`` from ``match_pattern()``.
    """
    payload = json.loads(event_path.read_text())
    events = [EventSpan(**item) for item in payload]
    pattern, _ = parse_query(query)
    return match_pattern(video_id, events, pattern)
