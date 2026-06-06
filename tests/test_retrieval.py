import pytest

from temolog.retrieval import retrieve_captions, retrieve_events, summarize_event
from temolog.retrieval import build_caption_anchors, build_event_anchors, build_window_anchors, retrieve_anchors
from temolog.types import CaptionRecord, EventSpan, RetrievalAnchor


def test_retrieve_captions_returns_relevant_matches():
    captions = [
        CaptionRecord("demo", 0, 0.0, "a man sitting in a chair in front of a computer"),
        CaptionRecord("demo", 1, 1.0, "a man standing in a room with a bag"),
        CaptionRecord("demo", 2, 2.0, "a dog sleeping on a couch"),
    ]

    results = retrieve_captions("sitting in front of computer", captions, top_k=2)

    assert len(results) == 2
    assert "sitting" in results[0].text.lower()


def test_summarize_event_includes_time_predicate_and_args():
    event = EventSpan(
        type="give",
        args={"subject": "person", "object": "bag", "recipient": "woman"},
        start_time=12.0,
        end_time=15.0,
        frame_start=60,
        frame_end=75,
    )

    summary = summarize_event(event)

    assert "12.0-15.0s" in summary
    assert "give" in summary
    assert "subject=person" in summary
    assert "object=bag" in summary
    assert "recipient=woman" in summary


def test_retrieve_events_returns_best_matching_event_first():
    events = [
        EventSpan("sit", {"subject": "person"}, 1.0, 3.0, 5, 15),
        EventSpan("give", {"subject": "person", "object": "bag", "recipient": "woman"}, 12.0, 15.0, 60, 75),
    ]

    ranked = retrieve_events("person gives bag to woman", events, top_k=1)

    assert len(ranked) == 1
    assert ranked[0][0].type == "give"
    assert ranked[0][2] > 0.0


def test_build_caption_anchors_creates_time_grounded_anchor():
    captions = [CaptionRecord("v1", 10, 2.0, "person holds a bag")]
    anchors = build_caption_anchors("v1", captions)
    assert anchors[0].anchor_type == "caption"
    assert anchors[0].start_time == 2.0
    assert "person holds a bag" in anchors[0].text


def test_build_event_anchors_uses_event_summary():
    events = [EventSpan("give", {"subject": "person", "object": "bag"}, 12.0, 15.0, 60, 75)]
    anchors = build_event_anchors("v1", events)
    assert anchors[0].anchor_type == "event"
    assert anchors[0].start_time == 12.0
    assert "give" in anchors[0].text
    assert "object=bag" in anchors[0].text


def test_build_window_anchors_groups_captions_by_time():
    captions = [
        CaptionRecord("v1", 0, 0.0, "person enters"),
        CaptionRecord("v1", 1, 2.0, "person holds bag"),
        CaptionRecord("v1", 2, 7.0, "person leaves"),
    ]
    anchors = build_window_anchors("v1", captions, window_seconds=5.0, stride_seconds=5.0)
    assert any(a.anchor_type == "window" for a in anchors)
    assert any("person enters" in a.text and "person holds bag" in a.text for a in anchors)


def test_build_window_anchors_rejects_non_positive_window_params():
    captions = [CaptionRecord("v1", 0, 1.0, "person enters")]
    with pytest.raises(ValueError):
        build_window_anchors("v1", captions, window_seconds=0.0)
    with pytest.raises(ValueError):
        build_window_anchors("v1", captions, stride_seconds=0.0)


def test_retrieve_anchors_returns_scored_sorted_anchors():
    anchors = [
        RetrievalAnchor("v1", "a1", "caption", "caption | 1.0s | person sits", 1.0, 1.0),
        RetrievalAnchor("v1", "a2", "event", "event | 12.0-15.0s | give | object=bag", 12.0, 15.0),
    ]
    ranked = retrieve_anchors("person gives bag", anchors, top_k=1)
    assert len(ranked) == 1
    assert ranked[0].score > 0.0
