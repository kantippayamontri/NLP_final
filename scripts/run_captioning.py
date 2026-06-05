"""Standalone captioning script for quick inspection.

Usage:
    python scripts/run_captioning.py 001YG
    python scripts/run_captioning.py 001YG --model florence2
    python scripts/run_captioning.py 001YG --model florence2 --fps 2
    python scripts/run_captioning.py data/Charades_v1_480/001YG.mp4

If captions are already cached under artifacts/captions/<video_id>_<model>.json,
they are loaded and printed immediately without re-running the model.
"""
import argparse
from pathlib import Path

from temolog.video_io import sample_video_frames
from temolog.captioning import generate_captions, load_cached_captions, save_captions

VIDEO_DIR = Path("data/Charades_v1_480")
CAPTION_DIR = Path("artifacts/captions")


def run_captioning(video_id: str, video_path: Path | None = None, model: str = "blip", fps: int = 5):
    if video_path is None:
        video_path = VIDEO_DIR / f"{video_id}.mp4"
    caption_cache = CAPTION_DIR / f"{video_id}_{model}.json"

    print(f"1. Sampling frames from {video_path} at {fps}fps...")
    frames = sample_video_frames(video_path, fps=fps)
    print(f"   Sampled {len(frames)} frames")

    print(f"2. Generating captions ({model})...")
    if caption_cache.exists():
        captions = load_cached_captions(caption_cache)
        print(f"   Loaded {len(captions)} cached captions")
    else:
        captions = generate_captions(video_id, frames, model=model)
        save_captions(caption_cache, captions)
        print(f"   Generated and cached {len(captions)} captions")

    print("\nCaptions:")
    for cap in captions:
        print(f"  [{cap.time_sec:>6.2f}s] {cap.text}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate and inspect captions for a video")
    parser.add_argument("video", nargs="?", default="001YG", help="Video ID or path to .mp4")
    parser.add_argument("--model", choices=["blip", "florence2"], default="florence2",
                        help="Captioning model (default: florence2)")
    parser.add_argument("--fps", type=int, default=5,
                        help="Frames per second to sample (default: 5)")
    args = parser.parse_args()

    raw_arg = args.video
    if Path(raw_arg).exists():
        video_path = Path(raw_arg)
        video_id = video_path.stem
    else:
        video_id = Path(raw_arg).stem
        video_path = None

    run_captioning(video_id, video_path, model=args.model, fps=args.fps)
