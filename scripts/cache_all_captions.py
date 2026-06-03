# Usage:
#     python scripts/cache_all_captions.py --video-dir data/Charades_v1_480 --model both
#     python scripts/cache_all_captions.py --model blip --fps 5 --limit 100
#     python scripts/cache_all_captions.py --model florence2 --fps 2 --limit 10
#
"""Batch caption caching for all videos in a folder.

Caches are saved to artifacts/captions/<video_id>_<model>.json.
Already-cached videos are skipped.
"""
import argparse
import time
from pathlib import Path

from temolog.video_io import sample_video_frames
from temolog.captioning import generate_captions, save_captions, load_cached_captions


def cache_all(
    video_dir: Path,
    caption_dir: Path,
    models: list[str],
    fps: int = 5,
    limit: int | None = None,
) -> None:
    videos = sorted(video_dir.glob("*.mp4"))
    if limit:
        videos = videos[:limit]

    skipped = 0
    done = 0
    failed = 0
    total = len(videos)

    for i, video_path in enumerate(videos):
        video_id = video_path.stem
        progress = f"[{i + 1}/{total}] {video_id}"

        for model in models:
            cache_path = caption_dir / f"{video_id}_{model}.json"
            if cache_path.exists():
                skipped += 1
                continue

            try:
                t0 = time.perf_counter()
                frames = sample_video_frames(video_path, fps=fps)
                captions = generate_captions(video_id, frames, model=model)
                save_captions(cache_path, captions)
                elapsed = time.perf_counter() - t0
                done += 1
                print(f"{progress}  {model:10s}  {len(frames):3d} frames  {len(captions):3d} captions  {elapsed:5.1f}s")
            except Exception as e:
                failed += 1
                print(f"{progress}  {model:10s}  FAILED: {e}")
                with open(caption_dir / "errors.log", "a") as f:
                    f.write(f"{video_id}  {model}  {e}\n")

    print(f"\nDone: {done} cached, {skipped} skipped, {failed} failed, {total} total")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch-cache captions for all videos in a folder")
    parser.add_argument("--video-dir", type=Path, default=Path("data/Charades_v1_480"),
                        help="Folder containing .mp4 videos (default: data/Charades_v1_480)")
    parser.add_argument("--caption-dir", type=Path, default=Path("artifacts/captions"),
                        help="Output folder for cached captions (default: artifacts/captions)")
    parser.add_argument("--model", choices=["blip", "florence2", "both"], default="both",
                        help="Model(s) to run (default: both)")
    parser.add_argument("--fps", type=int, default=5,
                        help="Frames per second (default: 5)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Max videos to process (for testing)")
    args = parser.parse_args()

    models = ["blip", "florence2"] if args.model == "both" else [args.model]

    cache_all(
        video_dir=args.video_dir,
        caption_dir=args.caption_dir,
        models=models,
        fps=args.fps,
        limit=args.limit,
    )
