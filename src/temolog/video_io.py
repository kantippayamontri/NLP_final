from pathlib import Path

import cv2


def sample_video_frames(video_path: Path, fps: int = 1) -> list[dict[str, object]]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    native_fps = capture.get(cv2.CAP_PROP_FPS) or 1.0
    stride = max(int(round(native_fps / fps)), 1)
    frames: list[dict[str, object]] = []
    index = 0

    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if index % stride == 0:
            frames.append(
                {
                    "frame_index": index,
                    "time_sec": index / native_fps,
                    "frame": frame,
                }
            )
        index += 1

    capture.release()
    return frames
