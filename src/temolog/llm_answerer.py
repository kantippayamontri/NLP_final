"""LLM answerer for the RAG fallback path.

Receives a user question + a small set of retrieved caption evidence and asks an
LLM to pick the best timestamp or abstain.  Only retrieved captions are ever
shown to the LLM — never the full video or full caption dataset.
"""

import os
import re

from temolog.types import CaptionRecord, EvidencePacket, QueryResult


def _build_evidence_prompt(query: str, event_lines: list[str], caption_lines: list[str]) -> str:
    structured = "\n".join(f"- {line}" for line in event_lines) or "- None"
    captions = "\n".join(f"- {line}" for line in caption_lines) or "- None"
    return (
        f"Question: {query}\n\n"
        f"Structured event evidence:\n{structured}\n\n"
        f"Caption evidence:\n{captions}\n\n"
        "Prefer structured event evidence when it directly answers the question. "
        "Use caption evidence to fill missing detail. "
        "If evidence is insufficient, say 'No confident answer'. "
        "Format: Answer: <your answer>. Explanation: <one sentence why>."
    )


def _call_llm(prompt: str) -> str:
    """Call an LLM API.  Returns the raw text response or a safe fallback."""
    try:
        import openai
        client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        return response.choices[0].message.content or "No confident answer"
    except Exception:
        return "No confident answer"


def _extract_answer(raw: str) -> str:
    """Extract the answer text after 'Answer:' or fall back to the full raw response."""
    if "Answer:" not in raw:
        return raw.strip()
    match = re.search(r"Answer:\s*(.+?)(?:\.\s*Explanation:|\.\s*$|$)", raw, re.DOTALL)
    if match:
        answer = match.group(1).strip()
        if "explanation:" in answer.lower() or not answer:
            return raw.strip()
        return answer
    return raw.strip()


def answer_from_evidence(
    query: str,
    event_lines: list[str],
    caption_lines: list[str],
    *,
    route: str,
) -> QueryResult:
    """Ask the LLM to answer *query* using structured event evidence plus captions."""
    prompt = _build_evidence_prompt(query, event_lines, caption_lines)
    raw = _call_llm(prompt)
    evidence = event_lines + caption_lines

    if "no confident answer" in raw.lower():
        return QueryResult(
            route=route,
            answer=None,
            explanation="LLM could not find a confident answer in the evidence.",
            confidence=0.0,
            evidence=evidence,
        )

    base_confidence = 0.75 if event_lines else 0.55
    answer = _extract_answer(raw)
    return QueryResult(
        route=route,
        answer=[answer],
        explanation=raw,
        confidence=base_confidence,
        evidence=evidence,
    )


def answer_from_captions(query: str, captions: list[CaptionRecord]) -> QueryResult:
    """Ask the LLM to answer *query* using only the provided *captions*."""
    caption_lines = [f"{c.time_sec}s: {c.text}" for c in captions]
    return answer_from_evidence(query, [], caption_lines, route="rag")


def _build_packet_prompt(query: str, packets: list[EvidencePacket]) -> str:
    """Build prompt from evidence packets."""
    packet_blocks = []
    for index, packet in enumerate(packets, start=1):
        events = "\n".join(f"- {line}" for line in packet.event_lines) or "- None"
        captions = "\n".join(f"- {line}" for line in packet.caption_lines) or "- None"
        packet_blocks.append(
            f"Packet {index}: {packet.start_time:.1f}-{packet.end_time:.1f}s\n"
            f"Anchor: {packet.anchor.text}\n"
            f"Events:\n{events}\n"
            f"Captions:\n{captions}"
        )

    evidence = "\n\n".join(packet_blocks) or "None"
    return (
        f"Question: {query}\n\n"
        f"Evidence packets:\n{evidence}\n\n"
        "Answer only from the evidence above. "
        "Prefer timestamps or time windows from the packets. "
        "If the evidence is not sufficient, say 'No confident answer'. "
        "Format: Answer: <answer>. Explanation: <one sentence why>."
    )


def _packet_confidence(packet: EvidencePacket) -> float:
    if packet.event_lines and packet.caption_lines:
        return 0.8
    if packet.caption_lines:
        return 0.7
    if packet.event_lines:
        return 0.65
    return 0.0


def answer_from_packets(
    query: str,
    packets: list[EvidencePacket],
    *,
    route: str,
) -> QueryResult:
    """Ask the LLM to answer *query* using temporal RAG evidence packets."""
    if not packets:
        return QueryResult(
            route=route,
            answer=None,
            explanation="No temporal RAG evidence packets were provided.",
            confidence=0.0,
            evidence=[],
        )

    prompt = _build_packet_prompt(query, packets)
    raw = _call_llm(prompt)
    evidence = [
        f"{packet.start_time:.1f}-{packet.end_time:.1f}s | {packet.anchor.anchor_type} | {packet.anchor.text}"
        for packet in packets
    ]

    if "no confident answer" in raw.lower():
        return QueryResult(
            route=route,
            answer=None,
            explanation="LLM could not find a confident answer in temporal RAG packets.",
            confidence=0.0,
            evidence=evidence,
        )

    answer = _extract_answer(raw)
    confidence = _packet_confidence(packets[0]) if packets else 0.0
    return QueryResult(
        route=route,
        answer=[answer],
        explanation=raw,
        confidence=confidence,
        evidence=evidence,
    )
