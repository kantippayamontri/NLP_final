# Usage:
#     python scripts/benchmark_methods.py                       # all 10 videos, both methods
#     python scripts/benchmark_methods.py --videos 001YG 003WS  # specific videos
#     python scripts/benchmark_methods.py --methods dep         # dep only
#     python scripts/benchmark_methods.py --gap-threshold 2.0   # tighter merging
"""Benchmark dep vs SRL predicate extraction using Florence-2 captions."""
import argparse
import time
from pathlib import Path

from temolog.captioning import load_cached_captions
from temolog.logic import extract_predicates
from temolog.events import merge_predicates_to_events
from temolog.charades import load_charades_actions
from temolog.evaluation import score_charades_alignment

CAPTION_DIR = Path("artifacts/captions")
CHARADES_CSV = Path("data/Charades/Charades_v1_train.csv")
CHARADES_CLASSES = Path("data/Charades/Charades_v1_classes.txt")

BENCHMARK_VIDEOS = [
    "001YG", "003WS", "00NN7", "00ZCA", "013SD",
    "01O27", "01K8X", "00HFP", "00MFE", "015XE",
]


def run_method(video_id: str, method: str, annotations: list, gap_threshold: float = 0.6) -> dict:
    cache_path = CAPTION_DIR / f"{video_id}_florence2.json"
    captions = load_cached_captions(cache_path)

    t0 = time.time()
    predicates = []
    for cap in captions:
        preds = extract_predicates(cap.text, frame_index=cap.frame_index, time_sec=cap.time_sec, method=method)
        predicates.extend(preds)
    events = merge_predicates_to_events(predicates, gap_threshold=gap_threshold)
    elapsed = time.time() - t0

    video_annotations = [a for a in annotations if a.video_id == video_id]
    summary = score_charades_alignment(events, video_annotations)

    return {
        "video_id": video_id,
        "method": method,
        "num_captions": len(captions),
        "num_predicates": len(predicates),
        "num_events": len(events),
        "matched": summary["matched"],
        "total": summary["total_annotations"],
        "time": round(elapsed, 1),
    }


def print_table(results: list[dict]):
    header = f"{'Video':7s} {'Method':>4s} {'Preds':>6s} {'Events':>6s} {'Matched':>7s} {'Total':>5s} {'Match%':>6s} {'Time':>6s}"
    print(f"\n{header}")
    print("-" * len(header))

    totals = {"dep": {"preds": 0, "events": 0, "matched": 0, "total": 0, "time": 0.0},
              "srl": {"preds": 0, "events": 0, "matched": 0, "total": 0, "time": 0.0}}

    for r in results:
        m = r["method"]
        totals[m]["preds"] += r["num_predicates"]
        totals[m]["events"] += r["num_events"]
        totals[m]["matched"] += r["matched"]
        totals[m]["total"] += r["total"]
        totals[m]["time"] += r["time"]
        pct = f"{r['matched'] / r['total'] * 100:.1f}%" if r["total"] > 0 else "N/A"
        print(f"{r['video_id']:7s} {r['method']:>4s} {r['num_predicates']:>6d} {r['num_events']:>6d} {r['matched']:>7d} {r['total']:>5d} {pct:>6s} {r['time']:>5.1f}s")

    print("-" * len(header))
    for m in ["dep", "srl"]:
        t = totals[m]
        pct = f"{t['matched'] / t['total'] * 100:.1f}%" if t["total"] > 0 else "N/A"
        avg_p = t["preds"] / len(results) * 2  # *2 because half the results are this method
        avg_e = t["events"] / (len(results) // 2)
        print(f"{'TOTAL':7s} {m:>4s} {t['preds']:>6d} {t['events']:>6d} {t['matched']:>7d} {t['total']:>5d} {pct:>6s} {t['time']:>5.1f}s")
    print()


def main():
    parser = argparse.ArgumentParser(description="Benchmark dep vs SRL extraction on Florence-2 captions")
    parser.add_argument("--videos", nargs="+", default=BENCHMARK_VIDEOS)
    parser.add_argument("--methods", nargs="+", choices=["dep", "srl"], default=["dep", "srl"])
    parser.add_argument("--gap-threshold", type=float, default=0.6,
                        help="Max gap in seconds to merge into one event (default: 0.6)")
    args = parser.parse_args()

    print("Loading Charades annotations...")
    all_annotations = load_charades_actions(CHARADES_CSV, CHARADES_CLASSES)
    print(f"Loaded {len(all_annotations)} annotations\n")

    all_results = []
    for video_id in args.videos:
        for method in args.methods:
            cache_path = CAPTION_DIR / f"{video_id}_florence2.json"
            if not cache_path.exists():
                print(f"SKIP {video_id} ({method}): no florence2 cache")
                continue
            print(f"[{method}] Processing {video_id} ...", end=" ", flush=True)
            result = run_method(video_id, method, all_annotations, gap_threshold=args.gap_threshold)
            print(f"{result['num_predicates']} preds, {result['num_events']} events, "
                  f"{result['matched']}/{result['total']} matched ({result['time']:.1f}s)")
            all_results.append(result)

    print_table(all_results)


if __name__ == "__main__":
    main()
