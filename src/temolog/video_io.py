from pathlib import Path

import cv2


def sample_video_frames(video_path: Path, fps: int = 1) -> list[dict[str, object]]:
    """Read a video and return one frame per second (default 1 fps).

    Opens the video with OpenCV, reads every frame, but only keeps 1 frame
    out of every ``stride`` frames so we don't send 24-30 frames/sec to the
    expensive BLIP captioning step.

    Parameters:
        video_path: absolute or relative path to an .mp4 / .avi / … file.
        fps:        target sampling rate (default 1 → one frame per second).

    Returns:
        A list of dicts, each with keys:
            - ``frame_index``:  0-based position in the original video.
            - ``time_sec``:     seconds elapsed since video start.
            - ``frame``:        the raw OpenCV BGR numpy array (height × width × 3).

    Raises:
        ValueError: if the video cannot be opened (wrong path, codec, etc.).
    """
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
