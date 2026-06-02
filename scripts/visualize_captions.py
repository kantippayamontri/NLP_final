"""Generate an HTML visualization of sampled video frames + BLIP captions.

Usage:
    python scripts/visualize_captions.py 001YG
    python scripts/visualize_captions.py data/Charades_v1_480/001YG.mp4

Output:
    artifacts/visualizations/<video_id>_captions.html

Opens automatically in your default browser (unless --no-open is passed).
"""
import base64
import io
from pathlib import Path
import sys
import webbrowser

import cv2

from temolog.video_io import sample_video_frames
from temolog.captioning import generate_captions, load_cached_captions, save_captions

VIDEO_DIR = Path("data/Charades_v1_480")
CAPTION_DIR = Path("artifacts/captions")
OUTPUT_DIR = Path("artifacts/visualizations")


HTML_TEMPLATE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 40px; background: #f5f5f5; }}
  h1 {{ color: #333; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 20px; }}
  .card {{ background: white; border-radius: 8px; overflow: hidden; box-shadow: 0 2px 8px rgba(0,0,0,0.1); }}
  .card img {{ width: 100%; height: 200px; object-fit: cover; display: block; }}
  .caption {{ padding: 12px 16px; font-size: 14px; color: #444; }}
  .time {{ padding: 8px 16px 0; font-size: 12px; color: #888; text-transform: uppercase; letter-spacing: 0.5px; }}
</style>
</head>
<body>
<h1>{title}</h1>
<div class="grid">
{items}
</div>
</body>
</html>
"""

ITEM_TEMPLATE = """<div class="card">
  <div class="time">{time:.2f}s — frame {frame}</div>
  <img src="data:image/jpeg;base64,{img_b64}" alt="frame">
  <div class="caption">{caption}</div>
</div>
"""


def _encode_frame(frame) -> str:
    _, buf = cv2.imencode(".jpg", frame)
    return base64.b64encode(buf).decode("ascii")


def visualize_captions(video_id: str, video_path: Path | None = None, fps: int = 5, open_browser: bool = True):
    if video_path is None:
        video_path = VIDEO_DIR / f"{video_id}.mp4"
    caption_cache = CAPTION_DIR / f"{video_id}.json"
    output_path = OUTPUT_DIR / f"{video_id}_captions.html"

    print(f"1. Sampling frames from {video_path}...")
    frames = sample_video_frames(video_path, fps=fps)
    print(f"   Sampled {len(frames)} frames")

    print("2. Generating BLIP captions...")
    if caption_cache.exists():
        captions = load_cached_captions(caption_cache)
        print(f"   Loaded {len(captions)} cached captions")
    else:
        captions = generate_captions(video_id, frames)
        save_captions(caption_cache, captions)
        print(f"   Generated and cached {len(captions)} captions")

    print("3. Building HTML...")
    items: list[str] = []
    for frame_info, cap in zip(frames, captions):
        img_b64 = _encode_frame(frame_info["frame"])
        items.append(
            ITEM_TEMPLATE.format(
                time=cap.time_sec,
                frame=cap.frame_index,
                img_b64=img_b64,
                caption=cap.text,
            )
        )

    html = HTML_TEMPLATE.format(
        title=f"BLIP Captions — {video_id}",
        items="\n".join(items),
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html)
    print(f"   Saved to {output_path}")

    if open_browser:
        webbrowser.open(f"file://{output_path.resolve()}")


if __name__ == "__main__":
    raw_arg = sys.argv[1] if len(sys.argv) > 1 else "001YG"
    no_open = "--no-open" in sys.argv

    if Path(raw_arg).exists():
        video_path = Path(raw_arg)
        video_id = video_path.stem
    else:
        video_id = Path(raw_arg).stem
        video_path = None

    visualize_captions(video_id, video_path, open_browser=not no_open)
