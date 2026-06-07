import base64
from pathlib import Path

import cv2

from temolog.types import CaptionRecord, EventSpan, EvidencePacket


def _dedupe_times(times: list[float], *, tolerance: float = 0.25) -> list[float]:
    result: list[float] = []
    for time_sec in sorted(max(0.0, t) for t in times):
        if not result or abs(time_sec - result[-1]) > tolerance:
            result.append(time_sec)
    return result


def select_packet_frame_times(
    packet: EvidencePacket,
    captions: list[CaptionRecord],
    events: list[EventSpan],
    *,
    max_frames: int = 5,
) -> list[float]:
    anchor_mid = (packet.anchor.start_time + packet.anchor.end_time) / 2.0
    candidates = [packet.start_time, anchor_mid, packet.end_time]

    overlapping_event_mids = [
        (event.start_time + event.end_time) / 2.0
        for event in events
        if max(packet.start_time, event.start_time) <= min(packet.end_time, event.end_time)
    ]
    nearby_caption_times = [
        caption.time_sec
        for caption in captions
        if packet.start_time <= caption.time_sec <= packet.end_time
    ]

    candidates.extend(sorted(overlapping_event_mids, key=lambda t: abs(t - anchor_mid)))
    candidates.extend(sorted(nearby_caption_times, key=lambda t: abs(t - anchor_mid)))

    return _dedupe_times(candidates)[:max_frames]


def frame_cache_path(cache_dir: Path, video_id: str, time_sec: float) -> Path:
    timestamp_ms = int(round(max(0.0, time_sec) * 1000))
    return cache_dir / video_id / f"{timestamp_ms:010d}.jpg"


def extract_frame_at_time(
    video_path: Path,
    video_id: str,
    time_sec: float,
    *,
    cache_dir: Path = Path("artifacts/frames"),
) -> Path:
    output_path = frame_cache_path(cache_dir, video_id, time_sec)
    if output_path.exists():
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, time_sec) * 1000.0)
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"Could not extract frame at {time_sec:.3f}s from {video_path}")
        if not cv2.imwrite(str(output_path), frame):
            raise ValueError(f"Could not write frame cache: {output_path}")
    finally:
        capture.release()

    return output_path


def image_to_data_url(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"
