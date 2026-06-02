"""Standalone BLIP captioning script for quick inspection.

Usage:
    python scripts/run_blip_only.py 001YG
    python scripts/run_blip_only.py data/Charades_v1_480/001YG.mp4

If captions are already cached under artifacts/captions/<video_id>.json,
they are loaded and printed immediately without re-running BLIP.
"""
from pathlib import Path
import sys

from temolog.video_io import sample_video_frames
from temolog.captioning import generate_captions, load_cached_captions, save_captions

VIDEO_DIR = Path("data/Charades_v1_480")
CAPTION_DIR = Path("artifacts/captions")


def run_blip_only(video_id: str, video_path: Path | None = None):
    if video_path is None:
        video_path = VIDEO_DIR / f"{video_id}.mp4"
    caption_cache = CAPTION_DIR / f"{video_id}.json"

    print(f"1. Sampling frames from {video_path}...")
    frames = sample_video_frames(video_path, fps=5)
    print(f"   Sampled {len(frames)} frames")

    print("2. Generating BLIP captions...")
    if caption_cache.exists():
        captions = load_cached_captions(caption_cache)
        print(f"   Loaded {len(captions)} cached captions")
    else:
        captions = generate_captions(video_id, frames)
        save_captions(caption_cache, captions)
        print(f"   Generated and cached {len(captions)} captions")

    print("\nCaptions:")
    for cap in captions:
        print(f"  [{cap.time_sec:>6.2f}s] {cap.text}")


if __name__ == "__main__":
    raw_arg = sys.argv[1] if len(sys.argv) > 1 else "001YG"

    if Path(raw_arg).exists():
        video_path = Path(raw_arg)
        video_id = video_path.stem
    else:
        video_id = Path(raw_arg).stem
        video_path = None

    run_blip_only(video_id, video_path)
