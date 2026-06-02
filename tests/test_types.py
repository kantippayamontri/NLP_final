from temolog.types import CaptionRecord, EventSpan, QueryPattern


def test_types_module_exposes_core_dataclasses():
    caption = CaptionRecord(video_id="demo", frame_index=1, time_sec=0.5, text="a man holds a bag")
    event = EventSpan(
        type="hold",
        args={"subject": "man", "object": "bag"},
        start_time=0.0,
        end_time=1.0,
        frame_start=0,
        frame_end=1,
    )
    pattern = QueryPattern(steps=[{"predicate": "hold", "args": {"subject": "man"}}], operator=None)

    assert caption.text == "a man holds a bag"
    assert event.type == "hold"
    assert pattern.operator is None
