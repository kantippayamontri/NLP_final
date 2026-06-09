from pathlib import Path

import pytest

from backend.app.action_explainer import (
    _build_text_llm_prompt,
    _build_vlm_prompt,
    _parse_model_output,
    _call_text_llm,
    collect_action_evidence,
    explain_action,
    explain_with_text_llm,
    explain_with_vlm,
    find_action,
    select_action_frame_times,
    should_use_vlm,
)
from backend.app.schemas import TimelineAction


def _make_action(
    activity_type: str = "wash",
    start: float = 10.0,
    end: float = 15.0,
    raw_event_count: int = 5,
    action_id: str = "wash-001-10.0",
    recheck_status: str = "verified",
    recheck_confidence: float = 0.85,
    recheck_reason: str = "strong parser signal",
    parser_confidence: float = 0.80,
    evidence: list | None = None,
) -> TimelineAction:
    return TimelineAction(
        id=action_id,
        name=activity_type,
        activity_type=activity_type,
        predicate=activity_type,
        args={"subject": "person"},
        start=start,
        end=end,
        confidence=0.8,
        evidence=evidence or ["Merged from 5 raw parser events"],
        raw_event_count=raw_event_count,
        parser_confidence=parser_confidence,
        recheck_status=recheck_status,
        recheck_confidence=recheck_confidence,
        recheck_reason=recheck_reason,
    )


class TestFindAction:
    def test_finds_existing_action(self):
        actions = [_make_action("wash", 10.0, 15.0, action_id="wash-001")]
        assert find_action(actions, "wash-001") is not None

    def test_returns_none_for_unknown(self):
        actions = [_make_action("wash", 10.0, 15.0, action_id="wash-001")]
        assert find_action(actions, "nonexistent") is None

    def test_empty_list(self):
        assert find_action([], "any") is None


class TestShouldUseVlm:
    def test_noisy_action_uses_vlm(self):
        assert should_use_vlm(_make_action("draw", recheck_status="verified"), []) is True
        assert should_use_vlm(_make_action("clean", recheck_status="verified"), []) is True

    def test_uncertain_status_uses_vlm(self):
        assert should_use_vlm(_make_action("wash", recheck_status="uncertain"), []) is True

    def test_verified_non_noisy_skips_vlm(self):
        assert should_use_vlm(_make_action("wash", recheck_status="verified"), []) is False


class TestSelectActionFrameTimes:
    def test_short_action_uses_three_candidates(self):
        action = _make_action(start=5.0, end=5.8)
        times = select_action_frame_times(action)
        assert len(times) <= 3
        assert 5.0 in times

    def test_long_action_uses_five_candidates(self):
        action = _make_action(start=0.0, end=15.0)
        times = select_action_frame_times(action)
        assert len(times) >= 3

    def test_dedupe_nearby_timestamps(self):
        action = _make_action(start=5.0, end=5.1)
        times = select_action_frame_times(action)
        assert len(times) <= 2


class TestBuildPrompts:
    def test_text_llm_prompt_includes_action_type(self):
        action = _make_action("wash", 10.0, 15.0)
        prompt = _build_text_llm_prompt(action, ["Merged from 5 events"])
        assert "wash" in prompt
        assert "10.0-15.0s" in prompt
        assert "Summary:" in prompt

    def test_vlm_prompt_includes_proposed_action(self):
        action = _make_action("draw", 21.0, 28.0)
        prompt = _build_vlm_prompt(action, ["Recheck: uncertain (confidence=0.45)"])
        assert "draw" in prompt
        assert "21.0-28.0s" in prompt
        assert "Visible details:" in prompt
        assert "Action support:" in prompt


class TestParseModelOutput:
    def test_parses_valid_output(self):
        raw = "Summary: The person washes dishes.\nVisible details: yellow shirt; kitchen sink\nAction support: verified\nConfidence: 0.9\nExplanation: Visible soap and sink."
        summary, confidence, explanation, visual_details, action_support = _parse_model_output(raw)
        assert summary == "The person washes dishes."
        assert confidence == 0.9
        assert "soap" in explanation
        assert visual_details == ["yellow shirt", "kitchen sink"]
        assert action_support == "verified"

    def test_default_on_missing_fields(self):
        raw = "Some unstructured text"
        summary, confidence, explanation, visual_details, action_support = _parse_model_output(raw)
        assert confidence == 0.5
        assert visual_details == []
        assert action_support == "uncertain"

    def test_clamps_confidence(self):
        raw = "Summary: test\nConfidence: 2.5\nExplanation: test"
        _, confidence, _, _, _ = _parse_model_output(raw)
        assert 0.0 <= confidence <= 1.0


class TestExplainWithTextLlm:
    def test_fallback_when_no_api_key(self, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        action = _make_action("wash", 10.0, 15.0)
        summary, confidence, explanation = explain_with_text_llm(action, ["evidence line"])
        assert "labeled as 'wash'" in summary
        assert confidence > 0
        assert "Deterministic fallback" in explanation

    def test_uses_model_output_when_available(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "fake-key")
        def fake_llm(_prompt):
            return "Summary: Person washes dishes.\nConfidence: 0.8\nExplanation: Evidence supports it."
        monkeypatch.setattr(
            "backend.app.action_explainer._call_text_llm", fake_llm
        )
        action = _make_action("wash", 10.0, 15.0)
        summary, confidence, _ = explain_with_text_llm(action, ["evidence"])
        assert "washes" in summary
        assert confidence == 0.8


class TestExplainWithVlm:
    def test_no_frames_returns_zero_confidence(self, monkeypatch):
        monkeypatch.setattr(
            "backend.app.action_explainer.extract_frame_at_time",
            lambda *a, **kw: (_ for _ in ()).throw(ValueError("no video")),
        )
        action = _make_action("draw", 21.0, 28.0)
        summary, confidence, explanation = explain_with_vlm(
            "test", Path("/fake/video.mp4"), action, ["evidence"], [21.0, 24.5, 28.0]
        )
        assert confidence == 0.0
        assert "No frames" in explanation

    def test_vlm_unavailable_returns_zero_confidence(self, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "fake")
        def fake_extract(*a, **kw):
            return Path("/tmp/fake_frame.jpg")
        monkeypatch.setattr(
            "backend.app.action_explainer.extract_frame_at_time", fake_extract
        )
        monkeypatch.setattr(
            "backend.app.action_explainer.image_to_data_url",
            lambda _p: "data:image/jpeg;base64,AAA",
        )
        def fake_vlm(_messages):
            return "No confident answer: OPENROUTER_API_KEY is not set"
        monkeypatch.setattr(
            "backend.app.action_explainer._call_vlm", fake_vlm
        )
        action = _make_action("draw", 21.0, 28.0)
        summary, confidence, explanation = explain_with_vlm(
            "test", Path("/fake/video.mp4"), action, ["evidence"], [21.0]
        )
        assert confidence == 0.0
        assert "No confident answer" in explanation


class TestExplainAction:
    def test_text_llm_path_returns_text_llm_source(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "fake")
        def fake_llm(_prompt):
            return "Summary: done.\nConfidence: 0.7\nExplanation: ok."
        monkeypatch.setattr(
            "backend.app.action_explainer._call_text_llm", fake_llm
        )
        action = _make_action("wash", 10.0, 15.0, recheck_status="verified")
        result = explain_action("test", "wash-001-10.0", [action], [], [])
        assert result.source == "text_llm"
        assert result.confidence > 0

    def test_vlm_failure_falls_back_to_text_llm(self, monkeypatch, tmp_path):
        video_path = tmp_path / "test.mp4"
        video_path.write_text("fake")
        monkeypatch.setenv("OPENAI_API_KEY", "fake")
        monkeypatch.setenv("OPENROUTER_API_KEY", "fake")
        def fake_llm(_prompt):
            return "Summary: fallback.\nConfidence: 0.6\nExplanation: fallback."
        monkeypatch.setattr(
            "backend.app.action_explainer._call_text_llm", fake_llm
        )
        def fake_extract(*a, **kw):
            raise ValueError("no frames")
        monkeypatch.setattr(
            "backend.app.action_explainer.extract_frame_at_time", fake_extract
        )
        action = _make_action("draw", 21.0, 28.0, action_id="draw-001", recheck_status="uncertain")
        result = explain_action(
            "test", "draw-001", [action], [], [],
            video_path=video_path,
        )
        assert result.source == "text_llm"

    def test_vlm_success_returns_vlm_source(self, monkeypatch, tmp_path):
        video_path = tmp_path / "test.mp4"
        video_path.write_text("fake")
        monkeypatch.setenv("OPENROUTER_API_KEY", "fake")
        def fake_extract(*a, **kw):
            return tmp_path / "fake_frame.jpg"
        monkeypatch.setattr(
            "backend.app.action_explainer.extract_frame_at_time", fake_extract
        )
        monkeypatch.setattr(
            "backend.app.action_explainer.image_to_data_url",
            lambda _p: "data:image/jpeg;base64,AAA",
        )
        def fake_vlm(_messages):
            return "Summary: person draws.\nVisible details: person in yellow shirt; table nearby\nAction support: verified\nConfidence: 0.9\nExplanation: visible."
        monkeypatch.setattr(
            "backend.app.action_explainer._call_vlm", fake_vlm
        )
        action = _make_action("draw", 21.0, 28.0, action_id="draw-001", recheck_status="uncertain")
        result = explain_action(
            "test", "draw-001", [action], [], [],
            video_path=video_path,
        )
        assert result.source == "vlm"
        assert result.confidence > 0
        assert result.action_support == "verified"
        assert "person in yellow shirt" in result.visual_details

    def test_verified_normal_action_uses_vlm_when_available(self, monkeypatch, tmp_path):
        video_path = tmp_path / "test.mp4"
        video_path.write_text("fake")
        monkeypatch.setenv("OPENROUTER_API_KEY", "fake")
        monkeypatch.setattr(
            "backend.app.action_explainer.extract_frame_at_time",
            lambda *a, **kw: tmp_path / "fake_frame.jpg",
        )
        monkeypatch.setattr(
            "backend.app.action_explainer.image_to_data_url",
            lambda _p: "data:image/jpeg;base64,AAA",
        )
        monkeypatch.setattr(
            "backend.app.action_explainer._call_vlm",
            lambda _messages: "Summary: person holds an item.\nVisible details: yellow shirt; counter area\nAction support: verified\nConfidence: 0.82\nExplanation: frames show hand-object interaction.",
        )
        action = _make_action("hold", 2.2, 17.0, action_id="hold-001", recheck_status="verified")
        result = explain_action(
            "test", "hold-001", [action], [], [],
            video_path=video_path,
        )
        assert result.source == "rag+vlm"
        assert result.action_support == "verified"
        assert result.visual_details == ["yellow shirt", "counter area"]

    def test_unknown_action_raises_value_error(self):
        action = _make_action("wash")
        with pytest.raises(ValueError, match="Unknown action"):
            explain_action("test", "nonexistent", [action], [], [])

    def test_explanation_response_has_required_fields(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "fake")
        def fake_llm(_prompt):
            return "Summary: ok.\nConfidence: 0.7\nExplanation: ok."
        monkeypatch.setattr(
            "backend.app.action_explainer._call_text_llm", fake_llm
        )
        action = _make_action("wash", 10.0, 15.0, recheck_status="verified")
        result = explain_action("test", "wash-001-10.0", [action], [], [])
        assert result.action_id == "wash-001-10.0"
        assert result.activity_type == "wash"
        assert result.time_range == "10.0-15.0s"
        assert isinstance(result.summary, str) and len(result.summary) > 0
        assert isinstance(result.confidence, float)
        assert result.source in {"text_llm", "vlm"}
        assert isinstance(result.visual_details, list)
        assert result.action_support in {"verified", "uncertain", "rejected"}
        assert isinstance(result.fallback_reason, str)
        assert isinstance(result.evidence, list)
        assert isinstance(result.explanation, str)


class TestCollectActionEvidence:
    def test_includes_action_evidence(self):
        action = _make_action("wash", 10.0, 15.0, evidence=["custom evidence"])
        lines = collect_action_evidence(action, [], [])
        assert "custom evidence" in lines

    def test_includes_recheck_line(self):
        action = _make_action(
            "draw", 21.0, 28.0,
            recheck_status="uncertain",
            recheck_confidence=0.45,
            recheck_reason="noisy action type: draw",
        )
        lines = collect_action_evidence(action, [], [])
        recheck_line = [l for l in lines if "Recheck:" in l]
        assert len(recheck_line) == 1
        assert "uncertain" in recheck_line[0]
        assert "0.45" in recheck_line[0]
