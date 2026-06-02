from pathlib import Path
import sys

from temolog.video_io import sample_video_frames
from temolog.captioning import generate_captions, save_captions, load_cached_captions
from temolog.parsing import parse_text
from temolog.logic import dep_to_logic
from temolog.events import merge_predicates_to_events
from temolog.charades import load_charades_actions
from temolog.evaluation import score_charades_alignment

VIDEO_DIR = Path("data/Charades_v1_480")
CAPTION_DIR = Path("artifacts/captions")
CHARADES_CSV = Path("data/Charades/Charades_v1_train.csv")
CHARADES_CLASSES = Path("data/Charades/Charades_v1_classes.txt")


def run_pipeline(video_id: str, video_path: Path | None = None):
    if video_path is None:
        video_path = VIDEO_DIR / f"{video_id}.mp4"
    caption_cache = CAPTION_DIR / f"{video_id}.json"

    # 1. Sample frames
    print(f"1. Sampling frames from {video_path}...")
    frames = sample_video_frames(video_path, fps=5)
    print(f"   Sampled {len(frames)} frames")

    # 2. Generate or load captions
    print("2. Generating BLIP captions...")
    if caption_cache.exists():
        captions = load_cached_captions(caption_cache)
        print(f"   Loaded {len(captions)} cached captions")
    else:
        captions = generate_captions(video_id, frames)
        save_captions(caption_cache, captions)
        print(f"   Generated and cached {len(captions)} captions")

    # 3. Parse into predicates
    print("3. Parsing captions into predicates...")
    predicates = []
    for cap in captions:
        doc = parse_text(cap.text)
        preds = dep_to_logic(doc, frame_index=cap.frame_index, time_sec=cap.time_sec)
        predicates.extend(preds)
    print(f"   Extracted {len(predicates)} predicates")

    # 4. Merge into events
    print("4. Merging predicates into events...")
    events = merge_predicates_to_events(predicates)
    print(f"   Merged into {len(events)} events")
    for ev in events:
        print(f"   - {ev.type} ({ev.args}) @ {ev.start_time:.1f}-{ev.end_time:.1f}s")

    # 5. Load Charades ground truth
    print("5. Loading Charades ground truth...")
    annotations = load_charades_actions(CHARADES_CSV, CHARADES_CLASSES)
    video_annotations = [a for a in annotations if a.video_id == video_id]
    print(f"   Found {len(video_annotations)} annotated actions")
    for a in video_annotations:
        status = "+" if a.predicate else "?"
        print(f"   [{status}] {a.label} -> {a.predicate} @ {a.start_time:.1f}-{a.end_time:.1f}s")

    # 6. Score alignment
    print("6. Scoring alignment...")
    summary = score_charades_alignment(events, video_annotations)
    print(f"   Matched: {summary['matched']} / {summary['total_annotations']}")

    print("\nDone!")


if __name__ == "__main__":
    raw_arg = sys.argv[1] if len(sys.argv) > 1 else "001YG"

    if Path(raw_arg).exists():
        video_path = Path(raw_arg)
        video_id = video_path.stem
    else:
        video_id = Path(raw_arg).stem
        video_path = VIDEO_DIR / f"{video_id}.mp4"

    run_pipeline(video_id, video_path)
