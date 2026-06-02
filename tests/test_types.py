from temolog.types import CharadesActionSpan, PredicateRecord


def test_predicate_record_can_preserve_raw_and_normalized_action_metadata():
    record = PredicateRecord(
        predicate="walk",
        args={"subject": "person"},
        time_sec=2.0,
        frame_index=4,
        raw_predicate="jog",
        normalization_source="manual",
    )

    assert record.predicate == "walk"
    assert record.raw_predicate == "jog"
    assert record.normalization_source == "manual"


def test_charades_action_span_keeps_original_and_normalized_values():
    span = CharadesActionSpan(
        video_id="46GP8",
        class_id="c092",
        label="Holding a bag",
        start_time=11.9,
        end_time=21.2,
        predicate="hold",
        args={"subject": "person", "object": "bag"},
    )

    assert span.label == "Holding a bag"
    assert span.predicate == "hold"
    assert span.args["object"] == "bag"
