from temolog.llm_answerer import answer_from_packets
from temolog.retrieval import (
    build_caption_anchors,
    build_event_anchors,
    build_window_anchors,
    retrieve_anchors,
    summarize_event,
)
from temolog.types import CaptionRecord, EventSpan, EvidencePacket, QueryResult, RetrievalAnchor

ANCHOR_TOP_K = 20
PACKET_TOP_K = 3
NEIGHBOR_SECONDS = 5.0
MIN_PACKET_SCORE = 0.45


def build_retrieval_anchors(
    video_id: str,
    captions: list[CaptionRecord],
    events: list[EventSpan],
) -> list[RetrievalAnchor]:
    return (
        build_event_anchors(video_id, events)
        + build_caption_anchors(video_id, captions)
        + build_window_anchors(video_id, captions)
    )


def _overlaps(start: float, end: float, item_start: float, item_end: float) -> bool:
    return max(start, item_start) <= min(end, item_end)


def expand_anchor_to_packet(
    anchor: RetrievalAnchor,
    captions: list[CaptionRecord],
    events: list[EventSpan],
    *,
    neighbor_seconds: float = NEIGHBOR_SECONDS,
) -> EvidencePacket:
    band_start = max(0.0, anchor.start_time - neighbor_seconds)
    band_end = anchor.end_time + neighbor_seconds

    caption_lines = [
        f"{caption.time_sec:.1f}s: {caption.text}"
        for caption in captions
        if band_start <= caption.time_sec <= band_end
    ]

    event_lines = [
        summarize_event(event)
        for event in events
        if _overlaps(band_start, band_end, event.start_time, event.end_time)
    ]

    return EvidencePacket(
        video_id=anchor.video_id,
        packet_id=f"{anchor.anchor_id}:packet",
        anchor=anchor,
        event_lines=list(dict.fromkeys(event_lines)),
        caption_lines=list(dict.fromkeys(caption_lines)),
        start_time=band_start,
        end_time=band_end,
        retrieval_score=anchor.score,
    )


def build_evidence_packets(
    anchors: list[RetrievalAnchor],
    captions: list[CaptionRecord],
    events: list[EventSpan],
) -> list[EvidencePacket]:
    packets: list[EvidencePacket] = []
    seen: set[tuple] = set()

    for anchor in anchors:
        packet = expand_anchor_to_packet(anchor, captions, events)
        key = (
            round(packet.start_time, 1),
            round(packet.end_time, 1),
            tuple(packet.event_lines),
            tuple(packet.caption_lines),
        )
        if key in seen:
            continue
        seen.add(key)
        packets.append(packet)

    return packets


def packet_to_text(packet: EvidencePacket) -> str:
    events = "\n".join(f"- {line}" for line in packet.event_lines) or "- None"
    captions = "\n".join(f"- {line}" for line in packet.caption_lines) or "- None"
    return (
        f"Packet: {packet.start_time:.1f}-{packet.end_time:.1f}s\n"
        f"Anchor: {packet.anchor.text}\n"
        f"Events:\n{events}\n"
        f"Captions:\n{captions}"
    )


def rerank_packets(
    query: str,
    packets: list[EvidencePacket],
    *,
    top_k: int = PACKET_TOP_K,
) -> list[EvidencePacket]:
    if not packets:
        return []

    anchor_packets = [
        RetrievalAnchor(
            video_id=packet.video_id,
            anchor_id=packet.packet_id,
            anchor_type="packet",
            text=packet_to_text(packet),
            start_time=packet.start_time,
            end_time=packet.end_time,
            score=packet.retrieval_score,
        )
        for packet in packets
    ]

    ranked_anchors = retrieve_anchors(query, anchor_packets, top_k=top_k)
    packet_by_id = {packet.packet_id: packet for packet in packets}
    ranked_packets: list[EvidencePacket] = []

    for ranked_anchor in ranked_anchors:
        packet = packet_by_id[ranked_anchor.anchor_id]
        ranked_packets.append(
            EvidencePacket(
                video_id=packet.video_id,
                packet_id=packet.packet_id,
                anchor=packet.anchor,
                event_lines=packet.event_lines,
                caption_lines=packet.caption_lines,
                start_time=packet.start_time,
                end_time=packet.end_time,
                retrieval_score=packet.retrieval_score,
                rerank_score=ranked_anchor.score,
            )
        )

    return ranked_packets


def retrieve_temporal_packets(
    video_id: str,
    query: str,
    captions: list[CaptionRecord],
    events: list[EventSpan],
    *,
    anchor_top_k: int = ANCHOR_TOP_K,
    packet_top_k: int = PACKET_TOP_K,
) -> list[EvidencePacket]:
    anchors = build_retrieval_anchors(video_id, captions, events)
    top_anchors = retrieve_anchors(query, anchors, top_k=anchor_top_k)
    packets = build_evidence_packets(top_anchors, captions, events)
    return rerank_packets(query, packets, top_k=packet_top_k)


def run_temporal_rag(
    video_id: str,
    query: str,
    captions: list[CaptionRecord],
    events: list[EventSpan],
    *,
    route: str = "structured",
) -> QueryResult:
    ranked_packets = retrieve_temporal_packets(video_id, query, captions, events)

    if not ranked_packets or ranked_packets[0].rerank_score < MIN_PACKET_SCORE:
        return QueryResult(
            route=route,
            answer=None,
            explanation="No strong temporal RAG evidence packet found.",
            confidence=0.0,
            evidence=[packet_to_text(packet) for packet in ranked_packets],
        )

    return answer_from_packets(query, ranked_packets, route=route)
