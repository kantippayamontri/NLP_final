from temolog.temporal_rag import expand_anchor_to_packet, packet_to_text, build_evidence_packets, rerank_packets, run_temporal_rag
from temolog.types import CaptionRecord, EventSpan, RetrievalAnchor, EvidencePacket


def test_expand_anchor_to_packet_includes_neighbor_captions_and_events():
    anchor = RetrievalAnchor("v1", "a1", "event", "event | 12.0-15.0s | give | object=bag", 12.0, 15.0, 0.8)
    captions = [
        CaptionRecord("v1", 1, 9.0, "too early"),
        CaptionRecord("v1", 2, 11.5, "person approaches with bag"),
        CaptionRecord("v1", 3, 12.2, "person hands bag to woman"),
        CaptionRecord("v1", 4, 20.0, "too late"),
    ]
    events = [
        EventSpan("carry", {"subject": "person", "object": "bag"}, 10.5, 11.8, 50, 59),
        EventSpan("give", {"subject": "person", "object": "bag"}, 12.0, 15.0, 60, 75),
    ]
    packet = expand_anchor_to_packet(anchor, captions, events, neighbor_seconds=3.0)
    assert "11.5s: person approaches with bag" in packet.caption_lines
    assert "12.2s: person hands bag to woman" in packet.caption_lines
    assert any("give" in line for line in packet.event_lines)
    assert packet.start_time <= 10.5
    assert packet.end_time >= 15.0


def test_packet_to_text_contains_anchor_events_and_captions():
    anchor = RetrievalAnchor("v1", "a1", "event", "event | 12.0-15.0s | give | object=bag", 12.0, 15.0, 0.8)
    packet = expand_anchor_to_packet(anchor, [CaptionRecord("v1", 1, 12.2, "person hands bag")], [], neighbor_seconds=1.0)
    text = packet_to_text(packet)
    assert "Anchor:" in text
    assert "Captions:" in text
    assert "person hands bag" in text


def test_build_evidence_packets_deduplicates_time_bands():
    anchor1 = RetrievalAnchor("v1", "a1", "event", "event | 12.0-15.0s | give", 12.0, 15.0, 0.8)
    anchor2 = RetrievalAnchor("v1", "a2", "event", "event | 12.0-15.0s | give", 12.0, 15.0, 0.7)
    packets = build_evidence_packets([anchor1, anchor2], [CaptionRecord("v1", 1, 12.2, "person hands bag")], [])
    assert len(packets) == 1


def test_run_temporal_rag_abstains_when_no_packet_strong_enough(monkeypatch):
    monkeypatch.setattr("temolog.temporal_rag.retrieve_anchors", lambda *args, **kwargs: [])
    result = run_temporal_rag("v1", "some query", [], [], route="structured")
    assert result.answer is None
    assert result.confidence == 0.0


def test_run_temporal_rag_uses_retrieve_temporal_packets(monkeypatch):
    from temolog.temporal_rag import retrieve_temporal_packets, answer_from_packets, run_temporal_rag
    from temolog.types import QueryResult, EvidencePacket, RetrievalAnchor

    anchor = RetrievalAnchor("v1", "a1", "caption", "caption | 12.0s | person holds bag", 12.0, 12.0, 0.9)
    packet = EvidencePacket(
        video_id="v1",
        packet_id="p1",
        anchor=anchor,
        event_lines=[],
        caption_lines=["12.0s: person holds bag"],
        start_time=7.0,
        end_time=17.0,
        retrieval_score=0.9,
        rerank_score=0.8,
    )

    calls = {"retrieve": 0, "answer": 0}

    def fake_retrieve(*args, **kwargs):
        calls["retrieve"] += 1
        return [packet]

    def fake_answer(query, packets, *, route):
        calls["answer"] += 1
        return QueryResult(route, ["12.0s"], "ok", 0.7, [])

    monkeypatch.setattr("temolog.temporal_rag.retrieve_temporal_packets", fake_retrieve)
    monkeypatch.setattr("temolog.temporal_rag.answer_from_packets", fake_answer)

    result = run_temporal_rag("v1", "person hold bag", [], [], route="structured")

    assert result.route == "structured"
    assert result.answer == ["12.0s"]
    assert calls == {"retrieve": 1, "answer": 1}
