"""Caption retrieval for the RAG fallback path.

Reuses the existing Sentence-BERT model (``all-MiniLM-L6-v2``) from the baseline
module to embed both the user query and every frame caption, then returns the
top-k most similar captions by cosine similarity.
"""

from sentence_transformers.util import cos_sim

from temolog.baseline import get_model
from temolog.types import CaptionRecord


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