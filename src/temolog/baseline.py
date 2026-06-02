from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim

from temolog.types import CaptionRecord


_MODEL = None


def get_model() -> SentenceTransformer:
    global _MODEL
    if _MODEL is None:
        _MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _MODEL


def rank_captions(query: str, captions: list[CaptionRecord]) -> list[tuple[CaptionRecord, float]]:
    model = get_model()
    caption_vectors = model.encode([item.text for item in captions], convert_to_tensor=True)
    query_vector = model.encode(query, convert_to_tensor=True)
    scores = cos_sim(query_vector, caption_vectors)[0]
    paired = list(zip(captions, [float(score) for score in scores]))
    return sorted(paired, key=lambda item: item[1], reverse=True)
