from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim

from temolog.types import CaptionRecord

# ---------------------------------------------------------------------------
# Sentence-BERT baseline for caption-embedding retrieval.
#
# This is the comparison point: instead of parsing captions into structured
# predicates and reasoning over temporal order, the baseline just embeds
# every caption and the query into the same vector space and ranks by
# cosine similarity.  It serves as a simple "does temporal reasoning matter?"
# check — if TempoLog's symbolic matcher outperforms this embedding-only
# approach, that supports the hypothesis that explicit temporal logic is
# valuable for video retrieval tasks.
# ---------------------------------------------------------------------------

_MODEL = None


def get_model() -> SentenceTransformer:
    """Return the cached ``all-MiniLM-L6-v2`` model, downloading on first call.

    This is a 384-dimensional sentence-level embedding model (~80 MB).
    """
    global _MODEL
    if _MODEL is None:
        _MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _MODEL


def rank_captions(query: str, captions: list[CaptionRecord]) -> list[tuple[CaptionRecord, float]]:
    """Embed the query and every caption, then sort by cosine similarity.

    Each caption is encoded independently — there is no temporal
    awareness or entity tracking.  The highest-ranked caption is simply
    the one whose embedding is closest to the query embedding.

    Returns:
        A list of ``(CaptionRecord, score)`` tuples sorted from
        highest to lowest cosine similarity.
    """
    model = get_model()
    caption_vectors = model.encode([item.text for item in captions], convert_to_tensor=True)
    query_vector = model.encode(query, convert_to_tensor=True)
    scores = cos_sim(query_vector, caption_vectors)[0]
    paired = list(zip(captions, [float(score) for score in scores]))
    return sorted(paired, key=lambda item: item[1], reverse=True)
