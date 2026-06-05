from temolog.retrieval import retrieve_captions, retrieve_events, summarize_event
from temolog.types import CaptionRecord, EventSpan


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
