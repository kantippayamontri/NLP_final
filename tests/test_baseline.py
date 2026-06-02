from temolog.baseline import rank_captions
from temolog.types import CaptionRecord


def test_rank_captions_returns_highest_scoring_caption_first():
    captions = [
        CaptionRecord("demo", 0, 0.0, "a man holds a bag"),
        CaptionRecord("demo", 1, 1.0, "a dog sleeps on a couch"),
    ]
    results = rank_captions("man holding a bag", captions)

    assert results[0][0].text == "a man holds a bag"
