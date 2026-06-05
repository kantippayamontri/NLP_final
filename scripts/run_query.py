# Usage:
#     python scripts/run_query.py 0A8CF "person hold pen"
#     python scripts/run_query.py 01K8X "person hold plate" --min-event-duration 0.4
#     python scripts/run_query.py 0A8CF "person sit" --route symbolic
import argparse
from pathlib import Path

from temolog.captioning import load_cached_captions
from temolog.events import filter_short_events, merge_predicates_to_events
from temolog.llm_answerer import answer_from_captions, answer_from_evidence
from temolog.logic import extract_predicates
from temolog.matcher import match_pattern
from temolog.query import analyze_query, parse_query
from temolog.retrieval import retrieve_captions, retrieve_events
from temolog.router import decide_route
from temolog.symbolic_cache import get_or_build_events
from temolog.types import QueryResult
from temolog.video_io import sample_video_frames


def _get_events(
    video_id: str,
    captions: list,
    *,
    model: str,
    method: str,
    gap_threshold: float,
    min_event_duration: float,
    symbolic_cache_dir: Path = Path("artifacts/symbolic_cache"),
):
    def build_events():
        predicates = []
        for cap in captions:
            preds = extract_predicates(
                cap.text,
                frame_index=cap.frame_index,
                time_sec=cap.time_sec,
                method=method,
            )
            predicates.extend(preds)

        events = merge_predicates_to_events(predicates, gap_threshold=gap_threshold)
        return filter_short_events(events, min_duration=min_event_duration)

    events, cache_hit, cache_path = get_or_build_events(
        video_id=video_id,
        captions=captions,
        model=model,
        method=method,
        gap_threshold=gap_threshold,
        min_event_duration=min_event_duration,
        cache_dir=symbolic_cache_dir,
        builder=build_events,
    )
    print(f"Symbolic cache: {'hit' if cache_hit else 'miss'} ({cache_path})")
    return events


def run_symbolic(
    video_id: str,
    captions: list,
    query: str,
    pattern,
    *,
    model: str,
    method: str = "srl",
    gap_threshold: float = 0.6,
    min_event_duration: float = 0.4,
    symbolic_cache_dir: Path = Path("artifacts/symbolic_cache"),
) -> QueryResult:
    events = _get_events(
        video_id,
        captions,
        model=model,
        method=method,
        gap_threshold=gap_threshold,
        min_event_duration=min_event_duration,
        symbolic_cache_dir=symbolic_cache_dir,
    )

    matches = match_pattern(video_id, events, pattern)
    if not matches:
        return QueryResult(
            route="symbolic",
            answer=None,
            explanation=f"No events matched query '{query}'",
            confidence=0.0,
            evidence=[],
        )

    return QueryResult(
        route="symbolic",
        answer=[f"{m.start_time:.1f}-{m.end_time:.1f}s" for m in matches],
        explanation="\n".join(m.explanation for m in matches),
        confidence=0.95,
        evidence=[e.type for m in matches for e in m.matched_events],
    )


def run_structured(
    video_id: str,
    captions: list,
    query: str,
    *,
    events: list | None = None,
    model: str,
    method: str,
    gap_threshold: float = 0.6,
    min_event_duration: float = 0.4,
) -> QueryResult:
    if events is None:
        events = _get_events(
            video_id,
            captions,
            model=model,
            method=method,
            gap_threshold=gap_threshold,
            min_event_duration=min_event_duration,
        )
    ranked = retrieve_events(query, events, top_k=5)
    if not ranked or ranked[0][2] < 0.45:
        return QueryResult(
            route="structured",
            answer=None,
            explanation="No strong structured retrieval result",
            confidence=0.0,
            evidence=[],
        )

    event_lines = [summary for _, summary, _ in ranked]
    caption_lines = [f"{c.time_sec}s: {c.text}" for c in retrieve_captions(query, captions, top_k=3)]
    return answer_from_evidence(query, event_lines, caption_lines, route="structured")


def run_rag(video_id: str, captions: list, query: str) -> QueryResult:
    retrieved = retrieve_captions(query, captions, top_k=5)
    return answer_from_captions(query, retrieved)


def run_auto_route(
    video_id: str,
    captions: list,
    query: str,
    *,
    model: str,
    method: str,
    gap_threshold: float,
    min_event_duration: float,
) -> QueryResult:
    pattern, meta = analyze_query(query)
    decision = decide_route(query, pattern, meta)
    print(f"Router decision: {decision.primary_route} (score={decision.score:.2f}, reasons={decision.reasons})")

    if decision.primary_route == "rag":
        return run_rag(video_id, captions, query)

    events = None
    if decision.primary_route == "symbolic" and decision.allow_symbolic_exact:
        symbolic = run_symbolic(
            video_id,
            captions,
            query,
            pattern,
            model=model,
            method=method,
            gap_threshold=gap_threshold,
            min_event_duration=min_event_duration,
        )
        if symbolic.answer:
            return symbolic
        # If symbolic miss and we were in symbolic-first mode, try structured fallback
        if decision.primary_route == "symbolic":
            events = _get_events(
                video_id,
                captions,
                model=model,
                method=method,
                gap_threshold=gap_threshold,
                min_event_duration=min_event_duration,
            )

    structured = run_structured(
        video_id,
        captions,
        query,
        events=events,
        model=model,
        method=method,
        gap_threshold=gap_threshold,
        min_event_duration=min_event_duration,
    )
    if structured.answer:
        return structured

    return run_rag(video_id, captions, query)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a query against a video using symbolic or RAG fallback")
    parser.add_argument("video", help="Video ID or path to .mp4")
    parser.add_argument("query", help="Natural language query")
    parser.add_argument("--fps", type=int, default=5)
    parser.add_argument("--model", choices=["blip", "florence2"], default="florence2",
                        help="Captioning model (default: florence2)")
    parser.add_argument("--route", choices=["auto", "symbolic", "rag"], default="auto",
                        help="Query route: auto (router decides), symbolic (force SRL matching), or rag (force LLM)")
    parser.add_argument("--method", choices=["dep", "srl"], default="srl",
                        help="Predicate extraction method: dep (spaCy dep tree) or srl (HuggingFace SRL)")
    parser.add_argument("--gap-threshold", type=float, default=0.6,
                        help="Max gap in seconds to merge into one event (default: 0.6)")
    parser.add_argument("--min-event-duration", type=float, default=0.4,
                        help="Minimum event duration in seconds to match (default: 0.4)")
    args = parser.parse_args()

    raw_arg = args.video
    if Path(raw_arg).exists():
        video_path = Path(raw_arg)
        video_id = video_path.stem
    else:
        video_id = raw_arg
        video_path = Path("data/Charades_v1_480") / f"{video_id}.mp4"

    cache_path = Path("artifacts/captions") / f"{video_id}_{args.model}.json"
    if cache_path.exists():
        captions = load_cached_captions(cache_path)
    else:
        frames = sample_video_frames(video_path, fps=args.fps)
        from temolog.captioning import generate_captions, save_captions
        captions = generate_captions(video_id, frames, model=args.model)
        save_captions(cache_path, captions)

    if args.route == "rag":
        result = run_rag(video_id, captions, args.query)
    elif args.route == "symbolic":
        pattern, _ = parse_query(args.query)
        result = run_symbolic(video_id, captions, args.query, pattern, model=args.model, method=args.method, gap_threshold=args.gap_threshold, min_event_duration=args.min_event_duration)
    else:  # auto
        result = run_auto_route(video_id, captions, args.query, model=args.model, method=args.method, gap_threshold=args.gap_threshold, min_event_duration=args.min_event_duration)

    print(f"Route: {result.route}")
    print(f"Confidence: {result.confidence}")
    if result.answer:
        for i, ts in enumerate(result.answer, 1):
            print(f"  Match {i}: {ts}")
    else:
        print(f"Answer: None")
    print(f"Explanation: {result.explanation}")
    print("Evidence:")
    for ev in result.evidence:
        print(f"  - {ev}")


if __name__ == "__main__":
    main()
