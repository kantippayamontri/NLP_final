"""Caption retrieval for the RAG fallback path.

Reuses the existing Sentence-BERT model (``all-MiniLM-L6-v2``) from the baseline
module to embed both the user query and every frame caption, then returns the
top-k most similar captions by cosine similarity.
"""

from sentence_transformers.util import cos_sim

from temolog.baseline import get_model
from temolog.types import CaptionRecord, EventSpan, RetrievalAnchor


def retrieve_captions(query: str, captions: list[CaptionRecord], top_k: int = 5) -> list[CaptionRecord]:
    """Return the ``top_k`` captions most similar to *query* by cosine similarity."""
    if not captions:
        return []

    model = get_model()
    caption_texts = [c.text for c in captions]
    caption_vectors = model.encode(caption_texts, convert_to_tensor=True)
    query_vector = model.encode(query, convert_to_tensor=True)

    scores = cos_sim(query_vector, caption_vectors)[0]
    indexed_scores = [(i, float(scores[i])) for i in range(len(captions))]
    indexed_scores.sort(key=lambda x: x[1], reverse=True)

    return [captions[i] for i, _ in indexed_scores[:top_k]]


def summarize_event(event: EventSpan) -> str:
    """Return a compact, human-readable summary of an event for embedding/retrieval."""
    args = " | ".join(f"{key}={value}" for key, value in sorted(event.args.items()))
    return f"{event.start_time:.1f}-{event.end_time:.1f}s | {event.type} | {args}"


def retrieve_events(
    query: str,
    events: list[EventSpan],
    top_k: int = 5,
) -> list[tuple[EventSpan, str, float]]:
    """Return the ``top_k`` event summaries most similar to *query* by cosine similarity.

    Each result is a tuple of ``(EventSpan, summary_text, similarity_score)``.
    """
    if not events:
        return []

    model = get_model()
    summaries = [summarize_event(event) for event in events]
    summary_vectors = model.encode(summaries, convert_to_tensor=True)
    query_vector = model.encode(query, convert_to_tensor=True)

    scores = cos_sim(query_vector, summary_vectors)[0]
    indexed_scores = [(i, float(scores[i])) for i in range(len(events))]
    indexed_scores.sort(key=lambda item: item[1], reverse=True)

    return [(events[i], summaries[i], score) for i, score in indexed_scores[:top_k]]


def build_caption_anchors(video_id: str, captions: list[CaptionRecord]) -> list[RetrievalAnchor]:
    """Create one retrieval anchor per caption."""
    anchors: list[RetrievalAnchor] = []
    for caption in captions:
        text = f"caption | {caption.time_sec:.1f}s | {caption.text}"
        anchor = RetrievalAnchor(
            video_id=video_id,
            anchor_id=f"{video_id}_caption_{caption.frame_index}",
            anchor_type="caption",
            text=text,
            start_time=caption.time_sec,
            end_time=caption.time_sec,
            metadata={"frame_index": str(caption.frame_index), "model": caption.model},
        )
        anchors.append(anchor)
    return anchors


def build_event_anchors(video_id: str, events: list[EventSpan]) -> list[RetrievalAnchor]:
    """Create one retrieval anchor per event, reusing the existing summary format."""
    anchors: list[RetrievalAnchor] = []
    for i, event in enumerate(events):
        text = f"event | {summarize_event(event)}"
        args_str = " | ".join(f"{key}={value}" for key, value in sorted(event.args.items()))
        anchor = RetrievalAnchor(
            video_id=video_id,
            anchor_id=f"{video_id}_event_{i}",
            anchor_type="event",
            text=text,
            start_time=event.start_time,
            end_time=event.end_time,
            metadata={"predicate": event.type, "args": args_str},
        )
        anchors.append(anchor)
    return anchors


def build_window_anchors(
    video_id: str,
    captions: list[CaptionRecord],
    *,
    window_seconds: float = 8.0,
    stride_seconds: float = 4.0,
) -> list[RetrievalAnchor]:
    """Create rolling time-window anchors that group captions within each window."""
    if window_seconds <= 0 or stride_seconds <= 0:
        raise ValueError("window_seconds and stride_seconds must be positive")
    if not captions:
        return []

    max_time = max(c.time_sec for c in captions)
    anchors: list[RetrievalAnchor] = []
    window_start = 0.0
    window_idx = 0

    while window_start <= max_time:
        window_end = window_start + window_seconds
        window_captions = [c for c in captions if window_start <= c.time_sec < window_end]
        if window_captions:
            joined_text = " ".join(c.text for c in window_captions)
            text = f"window | {window_start:.1f}-{window_end:.1f}s | {joined_text}"
            anchor = RetrievalAnchor(
                video_id=video_id,
                anchor_id=f"{video_id}_window_{window_idx}",
                anchor_type="window",
                text=text,
                start_time=window_start,
                end_time=window_end,
                metadata={},
            )
            anchors.append(anchor)
        window_start += stride_seconds
        window_idx += 1

    return anchors


def retrieve_anchors(
    query: str,
    anchors: list[RetrievalAnchor],
    *,
    top_k: int = 20,
) -> list[RetrievalAnchor]:
    """Return the ``top_k`` anchors most similar to *query* by cosine similarity.

    Scores are written into fresh copies so the input list is not mutated.
    """
    if not anchors:
        return []

    model = get_model()
    anchor_texts = [a.text for a in anchors]
    anchor_vectors = model.encode(anchor_texts, convert_to_tensor=True)
    query_vector = model.encode(query, convert_to_tensor=True)

    scores = cos_sim(query_vector, anchor_vectors)[0]
    indexed_scores = [(i, float(scores[i])) for i in range(len(anchors))]
    indexed_scores.sort(key=lambda item: item[1], reverse=True)

    result: list[RetrievalAnchor] = []
    for i, score in indexed_scores[:top_k]:
        anchor = anchors[i]
        result.append(
            RetrievalAnchor(
                video_id=anchor.video_id,
                anchor_id=anchor.anchor_id,
                anchor_type=anchor.anchor_type,
                text=anchor.text,
                start_time=anchor.start_time,
                end_time=anchor.end_time,
                score=score,
                metadata=dict(anchor.metadata),
            )
        )
    return result
