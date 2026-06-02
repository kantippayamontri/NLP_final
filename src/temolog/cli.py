import argparse
import json
from pathlib import Path

from temolog.matcher import match_pattern
from temolog.query import parse_query
from temolog.types import EventSpan


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--video-id", default="demo")
    args = parser.parse_args()

    payload = json.loads(Path(args.events).read_text())
    events = [EventSpan(**item) for item in payload]
    pattern = parse_query(args.query)
    result = match_pattern(args.video_id, events, pattern)
    print(result.explanation)
    print(f"window={result.start_time:.1f}-{result.end_time:.1f}")


if __name__ == "__main__":
    main()
