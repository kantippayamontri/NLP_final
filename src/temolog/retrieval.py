"""Caption retrieval for the RAG fallback path.

Reuses the existing Sentence-BERT model (``all-MiniLM-L6-v2``) from the baseline
module to embed both the user query and every frame caption, then returns the
top-k most similar captions by cosine similarity.
"""

from sentence_transformers.util import cos_sim

from temolog.baseline import get_model
from temolog.types import CaptionRecord, EventSpan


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