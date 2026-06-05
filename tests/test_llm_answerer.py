from unittest.mock import patch

from temolog.llm_answerer import answer_from_captions
from temolog.types import CaptionRecord


def test_answer_from_captions_returns_timestamp_and_explanation():
    captions = [
        CaptionRecord("demo", 0, 12.0, "a man sitting in a chair in front of a computer"),
        CaptionRecord("demo", 1, 18.0, "a man sitting in a chair in a room"),
    ]

    with patch("temolog.llm_answerer._call_llm") as mock_call:
        mock_call.return_value = "Answer: around 12 seconds. The first caption shows a man sitting in front of a computer at 12.0s."
        result = answer_from_captions("when was he sitting in front of the computer?", captions)

    assert any("12" in a for a in result.answer)
    assert result.confidence > 0.5
    assert result.route == "rag"