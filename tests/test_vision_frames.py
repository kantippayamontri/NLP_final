from pathlib import Path

from temolog.types import CaptionRecord, EventSpan, EvidencePacket, RetrievalAnchor
from temolog.vision_frames import (
    _dedupe_times,
    extract_frame_at_time,
    frame_cache_path,
    image_to_data_url,
    select_packet_frame_times,
)


def test_select_packet_frame_times_uses_packet_context():
    anchor = RetrievalAnchor("v1", "a1", "event", "event | 12.0-15.0s | hold | object=bag", 12.0, 15.0, 0.9)
    packet = EvidencePacket(
        video_id="v1",
        packet_id="p1",
        anchor=anchor,
        event_lines=[],
        caption_lines=[],
        start_time=10.0,
        end_time=20.0,
        retrieval_score=0.9,
        rerank_score=0.8,
    )
    captions = [
        CaptionRecord("v1", 1, 11.0, "person walks"),
        CaptionRecord("v1", 2, 14.0, "person holds bag"),
        CaptionRecord("v1", 3, 30.0, "outside packet"),
    ]
    events = [EventSpan("hold", {"subject": "person", "object": "bag"}, 13.0, 15.0, 65, 75)]

    times = select_packet_frame_times(packet, captions, events, max_frames=5)

    assert 10.0 in times  # packet.start_time
    assert 20.0 in times  # packet.end_time
    assert 13.5 in times  # anchor midpoint
    assert 14.0 in times  # caption within packet
    assert len(times) <= 5


def test_select_packet_frame_times_respects_max_frames():
    anchor = RetrievalAnchor("v1", "a1", "event", "event", 10.0, 12.0, 0.9)
    packet = EvidencePacket("v1", "p1", anchor, [], [], 8.0, 14.0, 0.9, 0.8)
    captions = [
        CaptionRecord("v1", i, 9.0 + i * 0.5, f"caption {i}") for i in range(10)
    ]
    times = select_packet_frame_times(packet, captions, [], max_frames=3)
    assert len(times) <= 3


def test_dedupe_times_removes_close_duplicates():
    times = _dedupe_times([10.0, 10.1, 10.15, 11.0, 11.2, 15.0], tolerance=0.25)
    assert times == [10.0, 11.0, 15.0]


def test_frame_cache_path_format():
    path = frame_cache_path(Path("/tmp/cache"), "video123", 12.345)
    assert path == Path("/tmp/cache/video123/0000012345.jpg")


def test_extract_frame_returns_existing_cache(tmp_path: Path):
    """extract_frame_at_time should return cached path without re-extracting."""
    cache_dir = tmp_path / "frames"
    output_path = frame_cache_path(cache_dir, "v1", 5.0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(b"cached jpeg")

    result = extract_frame_at_time(tmp_path / "v1.mp4", "v1", 5.0, cache_dir=cache_dir)
    assert result == output_path
    assert result.read_bytes() == b"cached jpeg"


def test_image_to_data_url_returns_correct_format(tmp_path: Path):
    img_path = tmp_path / "test.jpg"
    img_path.write_bytes(b"fake jpeg bytes")
    url = image_to_data_url(img_path)
    assert url.startswith("data:image/jpeg;base64,")
    assert len(url) > len("data:image/jpeg;base64,")
