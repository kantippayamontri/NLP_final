# Usage:
#     python scripts/run_pipeline.py 001YG                              # florence2 + srl (defaults)
#     python scripts/run_pipeline.py 001YG --model blip --method dep    # BLIP + dep-tree
#     python scripts/run_pipeline.py 001YG --gap-threshold 0.6          # merge gap in seconds
#     python scripts/run_pipeline.py 001YG --min-event-duration 0.4     # filter short events

import argparse
from pathlib import Path

from temolog.video_io import sample_video_frames
from temolog.captioning import generate_captions, save_captions, load_cached_captions
from temolog.logic import extract_predicates
from temolog.events import merge_predicates_to_events, filter_short_events
from temolog.charades import load_charades_actions
from temolog.evaluation import score_charades_alignment

VIDEO_DIR = Path("data/Charades_v1_480")
CAPTION_DIR = Path("artifacts/captions")
CHARADES_CSV = Path("data/Charades/Charades_v1_train.csv")
CHARADES_CLASSES = Path("data/Charades/Charades_v1_classes.txt")


def run_pipeline(video_id: str, video_path: Path | None = None, model: str = "blip", method: str = "dep", gap_threshold: float = 0.6, min_event_duration: float = 0.4):
    if video_path is None:
        video_path = VIDEO_DIR / f"{video_id}.mp4"
    caption_cache = CAPTION_DIR / f"{video_id}_{model}.json"

    # 1. Sample frames
    print(f"1. Sampling frames from {video_path}...")
    fps = 5
    frames = sample_video_frames(video_path, fps=fps)
    print(f"   Sampled {len(frames)} frames")

    # 2. Generate or load captions
    print(f"2. Generating captions ({model})...")
    if caption_cache.exists():
        captions = load_cached_captions(caption_cache)
        print(f"   Loaded {len(captions)} cached captions")
    else:
        captions = generate_captions(video_id, frames, model=model)
        save_captions(caption_cache, captions)
        print(f"   Generated and cached {len(captions)} captions")

    # 3. Parse into predicates
    print(f"3. Parsing captions into predicates (method={method})...")
    predicates = []
    for cap in captions:
        preds = extract_predicates(cap.text, frame_index=cap.frame_index, time_sec=cap.time_sec, method=method)
        predicates.extend(preds)
    print(f"   Extracted {len(predicates)} predicates")

    # for _ in predicates:
    #     print(_)
    # exit()

    # 4. Merge into events
    print("4. Merging predicates into events...")
    events = merge_predicates_to_events(predicates, gap_threshold=gap_threshold)
    events = filter_short_events(events, min_duration=min_event_duration)
    print(f"   Merged into {len(events)} events")
    for ev in events:
        print(f"   - {ev.type} ({ev.args}) @ {ev.start_time:.1f}-{ev.end_time:.1f}s")
    exit()

    # 5. Load Charades ground truth
    print("5. Loading Charades ground truth...")
    annotations = load_charades_actions(CHARADES_CSV, CHARADES_CLASSES)
    for _ in annotations:
        print(_)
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
    parser = argparse.ArgumentParser(description="Run the full TempoLog pipeline on a video")
    parser.add_argument("video", nargs="?", default="001YG", help="Video ID or path to .mp4")
    parser.add_argument("--model", choices=["blip", "florence2"], default="florence2",
                        help="Captioning model (default: florence2)")
    parser.add_argument("--method", choices=["dep", "srl"], default="srl",
                        help="Predicate extraction method: dep (spaCy dep tree) or srl (HuggingFace SRL)")
    parser.add_argument("--gap-threshold", type=float, default=0.6,
                        help="Max gap in seconds to merge into one event (default: 0.6)")
    parser.add_argument("--min-event-duration", type=float, default=0.4,
                        help="Minimum event duration in seconds (default: 0.4)")
    args = parser.parse_args()

    raw_arg = args.video
    if Path(raw_arg).exists():
        video_path = Path(raw_arg)
        video_id = video_path.stem
    else:
        video_id = Path(raw_arg).stem
        video_path = VIDEO_DIR / f"{video_id}.mp4"

    run_pipeline(video_id, video_path, model=args.model, method=args.method, gap_threshold=args.gap_threshold, min_event_duration=args.min_event_duration)
