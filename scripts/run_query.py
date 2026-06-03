import argparse
from pathlib import Path

from temolog.captioning import load_cached_captions
from temolog.events import merge_predicates_to_events
from temolog.llm_answerer import answer_from_captions
from temolog.logic import dep_to_logic
from temolog.matcher import match_pattern
from temolog.parsing import parse_text
from temolog.query import parse_query
from temolog.retrieval import retrieve_captions
from temolog.router import route_query
from temolog.types import QueryResult
from temolog.video_io import sample_video_frames


def _has_unresolved_predicate(pattern) -> bool:
    """Return True if any query step has no canonical predicate (unknown verb)."""
    return any(step.get("predicate") is None for step in pattern.steps)


def run_symbolic(video_id: str, captions: list, query: str, pattern) -> QueryResult:
    predicates = []
    for cap in captions:
        doc = parse_text(cap.text)
        preds = dep_to_logic(doc, frame_index=cap.frame_index, time_sec=cap.time_sec)
        predicates.extend(preds)

    events = merge_predicates_to_events(predicates)
    try:
        match = match_pattern(video_id, events, pattern)
    except ValueError:
        return QueryResult(
            route="symbolic",
            answer=None,
            explanation=f"No events matched query '{query}'",
            confidence=0.0,
            evidence=[],
        )

    return QueryResult(
        route="symbolic",
        answer=f"{match.start_time:.1f}-{match.end_time:.1f}",
        explanation=match.explanation,
        confidence=match.confidence,
        evidence=[e.type for e in match.matched_events],
    )


def run_rag(video_id: str, captions: list, query: str) -> QueryResult:
    retrieved = retrieve_captions(query, captions, top_k=5)
    return answer_from_captions(query, retrieved)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a query against a video using symbolic or RAG fallback")
    parser.add_argument("video", help="Video ID or path to .mp4")
    parser.add_argument("query", help="Natural language query")
    parser.add_argument("--fps", type=int, default=5)
    parser.add_argument("--model", choices=["blip", "florence2"], default="blip",
                        help="Captioning model (default: blip)")
    parser.add_argument("--route", choices=["auto", "symbolic", "rag"], default="auto",
                        help="Query route: auto (router decides), symbolic (force dep-tree matching), or rag (force LLM)")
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

    pattern = parse_query(args.query)

    if args.route == "rag":
        result = run_rag(video_id, captions, args.query)
    elif args.route == "symbolic":
        result = run_symbolic(video_id, captions, args.query, pattern)
    else:  # auto
        if _has_unresolved_predicate(pattern):
            print(f"Verb not in canonical predicates — falling back to RAG.")
            result = run_rag(video_id, captions, args.query)
        elif route_query(args.query) == "symbolic":
            result = run_symbolic(video_id, captions, args.query, pattern)
        else:
            result = run_rag(video_id, captions, args.query)

    print(f"Route: {result.route}")
    print(f"Answer: {result.answer}")
    print(f"Confidence: {result.confidence}")
    print(f"Explanation: {result.explanation}")
    print("Evidence:")
    for ev in result.evidence:
        print(f"  - {ev}")


if __name__ == "__main__":
    main()