import os
import re
from pathlib import Path

from temolog.temporal_rag import packet_to_text
from temolog.types import CaptionRecord, EventSpan, EvidencePacket, QueryResult
from temolog.vision_frames import extract_frame_at_time, image_to_data_url, select_packet_frame_times

VISION_FALLBACK_ROUTE = "vision_fallback"
VISION_CONFIDENCE_THRESHOLD = 0.45
VISION_MODEL = "qwen/qwen3-vl-32b-instruct"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def _build_vision_prompt(query: str, packet: EvidencePacket) -> str:
    return (
        f"Question: {query}\n\n"
        f"Temporal evidence packet:\n{packet_to_text(packet)}\n\n"
        "Use the attached video frames to verify or correct the temporal evidence. "
        "Answer only if the frames visually support it. "
        "If the frames do not show enough evidence, say No confident answer.\n\n"
        "Format exactly:\n"
        "Answer: <answer or No confident answer>\n"
        "Confidence: <number from 0.0 to 1.0>\n"
        "Explanation: <one sentence>"
    )


def _build_messages(query: str, packet: EvidencePacket, frame_paths: list[Path]) -> list[dict]:
    content = [{"type": "text", "text": _build_vision_prompt(query, packet)}]
    for frame_path in frame_paths:
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": image_to_data_url(frame_path), "detail": "high"},
            }
        )
    return [{"role": "user", "content": content}]


def _parse_confidence(raw: str) -> float:
    match = re.search(r"Confidence:\s*([01](?:\.\d+)?)", raw, re.IGNORECASE)
    if not match:
        return 0.0
    return max(0.0, min(1.0, float(match.group(1))))


def _parse_answer(raw: str) -> str | None:
    match = re.search(r"Answer:\s*(.+)", raw, re.IGNORECASE)
    if not match:
        return None
    answer = match.group(1).strip()
    if "no confident answer" in answer.lower():
        return None
    return answer


def answer_from_vlm(
    query: str,
    packet: EvidencePacket,
    frame_paths: list[Path],
    *,
    confidence_threshold: float = VISION_CONFIDENCE_THRESHOLD,
) -> QueryResult:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        return QueryResult(
            route=VISION_FALLBACK_ROUTE,
            answer=None,
            explanation="No confident answer: OPENROUTER_API_KEY is not set",
            confidence=0.0,
            evidence=[],
        )

    try:
        import openai

        client = openai.OpenAI(
            base_url=os.environ.get("OPENROUTER_BASE_URL", OPENROUTER_BASE_URL),
            api_key=api_key,
        )
        extra_headers = {}
        if os.environ.get("OPENROUTER_HTTP_REFERER"):
            extra_headers["HTTP-Referer"] = os.environ["OPENROUTER_HTTP_REFERER"]
        if os.environ.get("OPENROUTER_TITLE"):
            extra_headers["X-OpenRouter-Title"] = os.environ["OPENROUTER_TITLE"]

        response = client.chat.completions.create(
            model=os.environ.get("OPENROUTER_MODEL", VISION_MODEL),
            messages=_build_messages(query, packet, frame_paths),
            temperature=0.0,
            extra_headers=extra_headers or None,
        )
        raw = response.choices[0].message.content or "No confident answer"
    except Exception as exc:
        raw = f"No confident answer: VLM API error ({type(exc).__name__})"

    confidence = _parse_confidence(raw)
    answer = _parse_answer(raw)

    evidence = [
        f"{packet.start_time:.1f}-{packet.end_time:.1f}s | {packet.anchor.anchor_type} | {packet.anchor.text}",
        *[str(path) for path in frame_paths],
    ]

    if answer is None or confidence < confidence_threshold:
        return QueryResult(VISION_FALLBACK_ROUTE, None, raw, confidence, evidence)

    return QueryResult(VISION_FALLBACK_ROUTE, [answer], raw, confidence, evidence)


def run_vision_fallback(
    video_id: str,
    video_path: Path,
    query: str,
    captions: list[CaptionRecord],
    events: list[EventSpan],
    packets: list[EvidencePacket],
    *,
    frame_cache_dir: Path = Path("artifacts/frames"),
    max_frames: int = 5,
    confidence_threshold: float = VISION_CONFIDENCE_THRESHOLD,
) -> QueryResult:
    if not packets:
        return QueryResult(
            VISION_FALLBACK_ROUTE, None, "No temporal packet available for vision fallback.", 0.0, []
        )

    packet = packets[0]
    frame_times = select_packet_frame_times(packet, captions, events, max_frames=max_frames)
    frame_paths = [
        extract_frame_at_time(video_path, video_id, time_sec, cache_dir=frame_cache_dir)
        for time_sec in frame_times
    ]

    return answer_from_vlm(query, packet, frame_paths, confidence_threshold=confidence_threshold)
