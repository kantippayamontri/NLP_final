from temolog.evaluation import score_charades_alignment
from temolog.types import CharadesActionSpan, EventSpan


def test_score_charades_alignment_counts_normalized_matches():
    events = [
        EventSpan(
            type="walk",
            args={"subject": "person"},
            start_time=12.0,
            end_time=15.0,
            frame_start=12,
            frame_end=15,
        )
    ]
    annotations = [
        CharadesActionSpan(
            video_id="46GP8",
            class_id="c147",
            label="Walking through a doorway",
            start_time=11.9,
            end_time=21.2,
            predicate="walk",
            args={"subject": "person"},
        )
    ]

    summary = score_charades_alignment(events, annotations)

    assert summary["matched"] == 1
    assert summary["total_annotations"] == 1


import json
from pathlib import Path

from temolog.cli import load_events_from_path


def test_load_events_from_path_builds_event_spans(tmp_path: Path):
    event_path = tmp_path / "events.json"
    event_path.write_text(
        json.dumps(
            [
                {
                    "type": "hold",
                    "args": {"subject": "person", "object": "bag"},
                    "start_time": 0.0,
                    "end_time": 1.0,
                    "frame_start": 0,
                    "frame_end": 1,
                }
            ]
        )
    )

    events = load_events_from_path(event_path)

    assert events[0].type == "hold"