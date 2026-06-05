import argparse
import json
from pathlib import Path

from temolog.matcher import match_pattern
from temolog.query import parse_query
from temolog.types import EventSpan


def load_events_from_path(event_path: Path) -> list[EventSpan]:
    payload = json.loads(event_path.read_text())
    return [EventSpan(**item) for item in payload]


def main() -> None:
    """Minimal CLI entry point for testing the matcher with pre-computed events.

    Invocation:
        python -m temolog.cli \\
            --events artifacts/events/demo.json \\
            --query "a man gives a bag to a woman and then leaves the room" \\
            --video-id demo

    The events JSON file must be a list of dicts matching the ``EventSpan``
    fields (type, args, start_time, end_time, frame_start, frame_end).
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--video-id", default="demo")
    args = parser.parse_args()

    events = load_events_from_path(Path(args.events))
    pattern, _ = parse_query(args.query)
    results = match_pattern(args.video_id, events, pattern)
    if not results:
        print("No match found")
        return
    for i, result in enumerate(results, 1):
        print(f"Match {i}: {result.explanation}")
        print(f"window={result.start_time:.1f}-{result.end_time:.1f}")


if __name__ == "__main__":
    main()