import sys
import types
from unittest.mock import patch

from temolog.llm_answerer import _build_evidence_prompt, _build_packet_prompt, _call_llm, _extract_answer, answer_from_captions, answer_from_evidence, answer_from_packets
from temolog.types import CaptionRecord, EvidencePacket, RetrievalAnchor


def test_answer_from_captions_returns_timestamp_and_explanation():
    captions = [
        CaptionRecord("demo", 0, 12.0, "a man sitting in a chair in front of a computer"),
        CaptionRecord("demo", 1, 18.0, "a man sitting in a chair in a room"),
    ]

    with patch("temolog.llm_answerer._call_llm") as mock_call:
        mock_call.return_value = "Answer: around 12.0s. Explanation: The first caption shows a man sitting in front of a computer."
        result = answer_from_captions("when was he sitting in front of the computer?", captions)

    assert any("12.0" in a for a in result.answer)
    assert result.confidence > 0.5
    assert result.route == "rag"


def test_build_evidence_prompt_includes_structured_and_caption_sections():
    prompt = _build_evidence_prompt(
        "when did person give bag",
        ["12.0-15.0s | give | subject=person | object=bag | recipient=woman"],
        ["12.2s: a man hands a bag to a woman"],
    )

    assert "Structured event evidence" in prompt
    assert "Caption evidence" in prompt
    assert "12.0-15.0s | give" in prompt
    assert "12.2s: a man hands a bag to a woman" in prompt


def test_answer_from_evidence_abstains_when_llm_abstains():
    with patch("temolog.llm_answerer._call_llm") as mock_call:
        mock_call.return_value = "No confident answer"
        result = answer_from_evidence(
            "when did person give bag",
            ["12.0-15.0s | give | subject=person | object=bag | recipient=woman"],
            ["12.2s: a man hands a bag to a woman"],
            route="structured",
        )

    assert result.answer is None
    assert result.confidence == 0.0
    assert result.route == "structured"


def test_answer_from_evidence_includes_llm_fallback_reason():
    with patch("temolog.llm_answerer._call_llm") as mock_call:
        mock_call.return_value = "No confident answer: OPENAI_API_KEY is not set"
        result = answer_from_evidence("when did person give bag", [], ["12.0s: person gives bag"], route="rag")

    assert result.answer is None
    assert "OPENAI_API_KEY" in result.explanation


def test_call_llm_reports_missing_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    result = _call_llm("Question: test")

    assert result == "No confident answer: OPENAI_API_KEY is not set"


def test_call_llm_uses_openai_compatible_env(monkeypatch):
    calls = {}

    class FakeClient:
        def __init__(self, *, api_key, base_url=None):
            calls["api_key"] = api_key
            calls["base_url"] = base_url
            self.chat = types.SimpleNamespace(
                completions=types.SimpleNamespace(create=self._create)
            )

        def _create(self, *, model, messages, temperature):
            calls["model"] = model
            calls["messages"] = messages
            calls["temperature"] = temperature
            message = types.SimpleNamespace(content="Answer: 12.0s. Explanation: evidence")
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("OPENAI_MODEL", "open-compatible-model")
    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=FakeClient))

    result = _call_llm("Question: test")

    assert result == "Answer: 12.0s. Explanation: evidence"
    assert calls == {
        "api_key": "test-key",
        "base_url": "https://example.test/v1",
        "model": "open-compatible-model",
        "messages": [{"role": "user", "content": "Question: test"}],
        "temperature": 0.0,
    }


def test_call_llm_reports_api_error(monkeypatch):
    class FakeClient:
        def __init__(self, *, api_key, base_url=None):
            self.chat = types.SimpleNamespace(
                completions=types.SimpleNamespace(create=self._create)
            )

        def _create(self, **kwargs):
            raise RuntimeError("boom")

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=FakeClient))

    result = _call_llm("Question: test")

    assert result == "No confident answer: LLM API error (RuntimeError)"


def test_extract_answer_preserves_decimal_timestamps():
    raw = "Answer: 12.5-15.0s. Explanation: person gives bag"
    result = _extract_answer(raw)
    assert result == "12.5-15.0s"


def test_extract_answer_preserves_single_decimal():
    raw = "Answer: 3.5s. Explanation: person sits"
    result = _extract_answer(raw)
    assert result == "3.5s"


def test_extract_answer_without_explanation():
    raw = "Answer: 12.5-15.0s."
    result = _extract_answer(raw)
    assert result == "12.5-15.0s"


def test_extract_answer_falls_back_to_raw():
    raw = "12.5-15.0s"
    result = _extract_answer(raw)
    assert result == "12.5-15.0s"


def test_extract_answer_strips_period_with_trailing_whitespace():
    raw = "Answer: 12.5-15.0s.   "
    result = _extract_answer(raw)
    assert result == "12.5-15.0s"


def test_extract_answer_handles_multiline_response():
    raw = "Answer: 12.5s\nto 15.0s. Explanation: person gives bag"
    result = _extract_answer(raw)
    assert result == "12.5s\nto 15.0s"


def test_extract_answer_handles_internal_period_without_explanation():
    raw = "Answer: At approx. 12.5s."
    result = _extract_answer(raw)
    assert result == "At approx. 12.5s"


def test_extract_answer_guards_against_explanation_leakage():
    raw = "Answer:\nExplanation: the person gives a bag"
    result = _extract_answer(raw)
    assert result == raw.strip()


def test_extract_answer_empty_answer_fallback():
    raw = "Answer:   "
    result = _extract_answer(raw)
    assert result == raw.strip()


def test_extract_answer_empty_after_label():
    raw = "Answer:"
    result = _extract_answer(raw)
    assert result == raw.strip()


def test_extract_answer_guards_against_newline_explanation_leakage():
    raw = "Answer: 12.5s\nExplanation: person gives bag"
    result = _extract_answer(raw)
    assert result == raw.strip()


def _make_packet():
    anchor = RetrievalAnchor("v1", "a1", "event", "event | 12.0-15.0s | give | object=bag", 12.0, 15.0, 0.8)
    return EvidencePacket(
        video_id="v1",
        packet_id="p1",
        anchor=anchor,
        event_lines=["12.0-15.0s | give | subject=person | object=bag"],
        caption_lines=["12.2s: person hands bag to woman"],
        start_time=10.0,
        end_time=17.0,
        retrieval_score=0.8,
        rerank_score=0.9,
    )


def test_build_packet_prompt_includes_packet_sections():
    prompt = _build_packet_prompt("when did person give bag", [_make_packet()])
    assert "Evidence packets" in prompt
    assert "Anchor:" in prompt
    assert "Events:" in prompt
    assert "Captions:" in prompt
    assert "12.2s: person hands bag to woman" in prompt


def test_answer_from_packets_preserves_timestamp():
    with patch("temolog.llm_answerer._call_llm") as mock_call:
        mock_call.return_value = "Answer: 12.0-15.0s. Explanation: evidence shows give event."
        result = answer_from_packets("when did person give bag", [_make_packet()], route="structured")

    assert result.answer == ["12.0-15.0s"]
    assert result.confidence == 0.8
    assert result.route == "structured"


def test_answer_from_packets_abstains_on_no_confident_answer():
    with patch("temolog.llm_answerer._call_llm") as mock_call:
        mock_call.return_value = "No confident answer"
        result = answer_from_packets("when did person give bag", [_make_packet()], route="structured")

    assert result.answer is None
    assert result.confidence == 0.0


def test_answer_from_packets_abstains_without_packets():
    with patch("temolog.llm_answerer._call_llm") as mock_call:
        result = answer_from_packets("when did person give bag", [], route="structured")

    mock_call.assert_not_called()
    assert result.answer is None
    assert result.confidence == 0.0
    assert result.evidence == []
