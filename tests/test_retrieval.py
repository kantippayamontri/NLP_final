from temolog.retrieval import retrieve_captions
from temolog.types import CaptionRecord


def test_retrieve_captions_returns_relevant_matches():
    captions = [
        CaptionRecord("demo", 0, 0.0, "a man sitting in a chair in front of a computer"),
        CaptionRecord("demo", 1, 1.0, "a man standing in a room with a bag"),
        CaptionRecord("demo", 2, 2.0, "a dog sleeping on a couch"),
    ]

    results = retrieve_captions("sitting in front of computer", captions, top_k=2)

    assert len(results) == 2
    assert "sitting" in results[0].text.lower()