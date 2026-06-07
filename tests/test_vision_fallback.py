from pathlib import Path

from temolog.types import CaptionRecord, EventSpan, EvidencePacket, QueryResult, RetrievalAnchor
from temolog.vision_fallback import (
    _build_vision_prompt,
    _build_messages,
    _parse_confidence,
    _parse_answer,
    _call_vlm,
    answer_from_vlm,
    run_vision_fallback,
    VISION_FALLBACK_ROUTE,
)


def _make_packet():
    anchor = RetrievalAnchor("v1", "a1", "event", "event | 12.0-15.0s | hold | object=bag", 12.0, 15.0, 0.9)
    return EvidencePacket(
        video_id="v1",
        packet_id="p1",
        anchor=anchor,
        event_lines=["12.0-15.0s | hold | subject=person object=bag"],
        caption_lines=["14.0s: person holds bag"],
        start_time=7.0,
        end_time=20.0,
        retrieval_score=0.9,
        rerank_score=0.8,
    )


def test_build_vision_prompt_contains_query_and_packet_info():
    packet = _make_packet()
    prompt = _build_vision_prompt("person hold bag", packet)
    assert "person hold bag" in prompt
    assert "12.0-15.0s" in prompt
    assert "Answer:" in prompt
    assert "Confidence:" in prompt


def test_build_messages_has_text_and_images(tmp_path):
    import cv2
    import numpy as np

    img = np.zeros((10, 10, 3), dtype=np.uint8)
    frame_a = tmp_path / "a.jpg"
    frame_b = tmp_path / "b.jpg"
    cv2.imwrite(str(frame_a), img)
    cv2.imwrite(str(frame_b), img)

    packet = _make_packet()
    messages = _build_messages("person hold bag", packet, [frame_a, frame_b])
    assert len(messages) == 1
    content = messages[0]["content"]
    types = [part["type"] for part in content]
    assert types == ["text", "image_url", "image_url"]


def test_parse_confidence_extracts_number():
    assert _parse_confidence("Confidence: 0.85\nExplanation: yes") == 0.85
    assert _parse_confidence("confidence: 0.3") == 0.3
    assert _parse_confidence("no match") == 0.0
    assert _parse_confidence("Confidence: 1.5") == 1.0


def test_parse_answer_extracts_answer():
    assert _parse_answer("Answer: person holds bag") == "person holds bag"
    assert _parse_answer("Answer: No confident answer") is None
    assert _parse_answer("no match") is None


def test_answer_from_vlm_no_api_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    result = answer_from_vlm("person hold bag", _make_packet(), [], confidence_threshold=0.45)
    assert result.route == VISION_FALLBACK_ROUTE
    assert result.answer is None
    assert result.confidence == 0.0


def test_answer_from_vlm_above_threshold(monkeypatch):
    monkeypatch.setattr(
        "temolog.vision_fallback._call_vlm",
        lambda messages: "Answer: person holds a bag at 12.0-15.0s\nConfidence: 0.85\nExplanation: clearly visible",
    )

    result = answer_from_vlm("person hold bag", _make_packet(), [], confidence_threshold=0.45)
    assert result.route == VISION_FALLBACK_ROUTE
    assert result.answer == ["person holds a bag at 12.0-15.0s"]
    assert result.confidence >= 0.8


def test_answer_from_vlm_below_threshold(monkeypatch):
    monkeypatch.setattr(
        "temolog.vision_fallback._call_vlm",
        lambda messages: "Answer: someone holds a bag\nConfidence: 0.3\nExplanation: barely visible",
    )

    result = answer_from_vlm("person hold bag", _make_packet(), [], confidence_threshold=0.45)
    assert result.route == VISION_FALLBACK_ROUTE
    assert result.answer is None
    assert 0.0 <= result.confidence <= 0.3


def test_answer_from_vlm_no_confident_answer_text(monkeypatch):
    monkeypatch.setattr(
        "temolog.vision_fallback._call_vlm",
        lambda messages: "Answer: No confident answer\nConfidence: 0.1\nExplanation: frames too blurry",
    )

    result = answer_from_vlm("person hold bag", _make_packet(), [], confidence_threshold=0.45)
    assert result.route == VISION_FALLBACK_ROUTE
    assert result.answer is None


def test_run_vision_fallback_empty_packets():
    result = run_vision_fallback("v1", Path("/tmp/v.mp4"), "q", [], [], [])
    assert result.route == VISION_FALLBACK_ROUTE
    assert result.answer is None
    assert result.confidence == 0.0
