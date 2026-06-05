# Usage:
#     python scripts/benchmark_models.py                            # BLIP + Florence-2, 10 videos
#     python scripts/benchmark_models.py --models florence2         # Florence-2 only
#     python scripts/benchmark_models.py --videos 001YG 003WS       # specific videos
#     python scripts/benchmark_models.py --gap-threshold 2.0        # tighter merging
"""Benchmark BLIP vs Florence-2 pipeline performance after improvements."""
import argparse
import time
from pathlib import Path

from temolog.captioning import load_cached_captions, generate_captions, save_captions
from temolog.video_io import sample_video_frames


BENCHMARK_VIDEOS = [
    "001YG", "003WS", "00NN7", "00ZCA", "013SD",
    "01O27", "01K8X", "00HFP", "00MFE", "015XE",
]


def run_benchmark(video_id: str, model: str, gap_threshold: float = 0.6) -> dict:
    video_path = Path("data/Charades_v1_480") / f"{video_id}.mp4"
    cache_path = Path("artifacts/captions") / f"{video_id}_{model}.json"

    t0 = time.time()
    if cache_path.exists():
        captions = load_cached_captions(cache_path)
        cached = True
    else:
        frames = sample_video_frames(video_path, fps=5)
        captions = generate_captions(video_id, frames, model=model)
        save_captions(cache_path, captions)
        cached = False
    cap_time = time.time() - t0

    from temolog.events import merge_predicates_to_events
    from temolog.logic import dep_to_logic
    from temolog.parsing import parse_text

    t0 = time.time()
    predicates = []
    for cap in captions:
        doc = parse_text(cap.text)
        preds = dep_to_logic(doc, cap.frame_index, cap.time_sec)
        predicates.extend(preds)
    events = merge_predicates_to_events(predicates, gap_threshold=gap_threshold)
    pred_time = time.time() - t0

    return {
        "video_id": video_id,
        "model": model,
        "num_captions": len(captions),
        "num_predicates": len(predicates),
        "num_events": len(events),
        "event_types": list(sorted(set(e.type for e in events))),
        "caption_time": round(cap_time, 1),
        "predicate_time": round(pred_time, 1),
        "cached": cached,
    }


def print_table(results: list[dict]):
    print(f"\n{'Video':7s} {'Model':>9s} {'Caps':>5s} {'Preds':>6s} {'Events':>6s} {'Event Types'}")
    print("-" * 80)
    totals = {"blip": {"caps": 0, "preds": 0, "events": 0},
              "florence2": {"caps": 0, "preds": 0, "events": 0}}

    for r in results:
        m = r["model"]
        totals[m]["caps"] += r["num_captions"]
        totals[m]["preds"] += r["num_predicates"]
        totals[m]["events"] += r["num_events"]
        types = ", ".join(r["event_types"][:5])
        if len(r["event_types"]) > 5:
            types += f" (+{len(r['event_types']) - 5})"
        print(f"{r['video_id']:7s} {r['model']:>9s} {r['num_captions']:>5d} {r['num_predicates']:>6d} {r['num_events']:>6d} {types}")

    print("-" * 80)
    for m in ["blip", "florence2"]:
        t = totals[m]
        avg_c = t["caps"] / 10
        avg_p = t["preds"] / 10
        avg_e = t["events"] / 10
        print(f"{'TOTAL':7s} {m:>9s} {t['caps']:>5d} {t['preds']:>6d} {t['events']:>6d}  ({avg_p:.1f} preds/vid)")
    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=["blip", "florence2"], default=["blip", "florence2"])
    parser.add_argument("--videos", nargs="+", default=BENCHMARK_VIDEOS)
    parser.add_argument("--gap-threshold", type=float, default=0.6,
                        help="Max gap in seconds to merge into one event (default: 0.6)")
    args = parser.parse_args()

    all_results = []
    for video_id in args.videos:
        for model in args.models:
            print(f"\n[{model}] Processing {video_id} ...", end=" ", flush=True)
            result = run_benchmark(video_id, model, gap_threshold=args.gap_threshold)
            tag = "(cached)" if result["cached"] else "(generated)"
            print(f"{result['num_predicates']} preds, {result['num_events']} events {tag}")
            all_results.append(result)

    print_table(all_results)


if __name__ == "__main__":
    main()
