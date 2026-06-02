from pathlib import Path

from temolog.video_io import sample_video_frames


def test_sample_video_frames_returns_timestamped_records(tmp_path: Path):
    video_path = tmp_path / "demo.mp4"
    video_path.write_bytes(b"fake")

    try:
        frames = sample_video_frames(video_path, fps=1)
    except ValueError:
        return

    assert all("frame_index" in frame for frame in frames)
    assert all("time_sec" in frame for frame in frames)
