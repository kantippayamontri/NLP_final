from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim

CANONICAL_PREDICATES = {
    "walk": "person walking",
    "hold": "person holding an object",
    "take": "person taking an object",
    "put": "person putting an object down",
    "open": "person opening an object",
    "close": "person closing an object",
    "sit": "person sitting",
    "stand": "person standing",
    "give": "person giving an object to another person",
    "leave": "person leaving a room or space",
    "enter": "person entering a room or space",
    "watch": "person watching a screen or object",
    "eat": "person eating or drinking",
    "throw": "person throwing an object",
    "carry": "person carrying an object while walking",
}

MANUAL_ALIASES = {
    "jog": "walk",
    "jogging": "walk",
    "walking": "walk",
    "grasp": "hold",
    "grabbing": "hold",
    "holding": "hold",
    "take": "take",
    "taking": "take",
    "pick up": "take",
    "picking up": "take",
    "putting": "put",
    "placing": "put",
    "opening": "open",
    "closing": "close",
    "sitting": "sit",
    "standing": "stand",
    "watching": "watch",
    "eating": "eat",
    "drinking": "eat",
    "throwing": "throw",
    "carrying": "carry",
}

_MODEL = None


def get_normalization_model() -> SentenceTransformer:
    global _MODEL
    if _MODEL is None:
        _MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _MODEL


def _nearest_canonical_predicate(text: str, threshold: float = 0.55) -> tuple[str | None, float]:
    model = get_normalization_model()
    labels = list(CANONICAL_PREDICATES.values())
    names = list(CANONICAL_PREDICATES.keys())
    text_vector = model.encode(text, convert_to_tensor=True)
    label_vectors = model.encode(labels, convert_to_tensor=True)
    scores = cos_sim(text_vector, label_vectors)[0]
    best_index = max(range(len(names)), key=lambda idx: float(scores[idx]))
    best_score = float(scores[best_index])
    if best_score < threshold:
        return None, best_score
    return names[best_index], best_score


def normalize_action_text(text: str, threshold: float = 0.55) -> dict[str, str | float | None]:
    """Normalize a surface action string to a canonical predicate.

    Strategy:
    1. Normalize input (`strip` + `lower`).
    2. If the normalized text appears in `MANUAL_ALIASES`, return the
       corresponding predicate immediately with `source: "manual"` and
       `score: 1.0`.
    3. Otherwise, compute embedding similarity against the
       `CANONICAL_PREDICATES` descriptions using a cached
       `SentenceTransformer` model. If the best match exceeds
       `threshold`, return that predicate with `source: "embedding"`
       and the similarity `score`.
    4. If no match passes the threshold, return
       `{"predicate": None, "source": "unmapped", "score": <best>}`.

    Returns:
        dict with keys:
          - "predicate": canonical predicate name or None
          - "source": one of "manual", "embedding", or "unmapped"
          - "score": float similarity (1.0 for manual alias matches)

    Examples:
        >>> normalize_action_text("walking")
        {"predicate": "walk", "source": "manual", "score": 1.0}

        >>> normalize_action_text("jog quickly")
        {"predicate": "walk", "source": "embedding", "score": 0.72}
    """
    lowered = text.strip().lower()
    if lowered in MANUAL_ALIASES:
        return {"predicate": MANUAL_ALIASES[lowered], "source": "manual", "score": 1.0}

    predicate, score = _nearest_canonical_predicate(lowered, threshold=threshold)
    if predicate is not None:
        return {"predicate": predicate, "source": "embedding", "score": score}

    return {"predicate": None, "source": "unmapped", "score": score}