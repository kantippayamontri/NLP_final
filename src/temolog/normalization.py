from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim

OBJECT_ALIASES = {
    "cups": "cup",
    "mug": "cup",
    "coffee cup": "cup",
    "water bottle": "bottle",
    "bottles": "bottle",
    "bags": "bag",
    "backpack": "bag",
    "purse": "bag",
    "cell phone": "phone",
    "cellphone": "phone",
    "remote control": "remote",
    "vacuum cleaner": "vacuum",
    "cabinets": "cabinet",
    "refrigerator": "fridge",
    "sofa": "couch",
    "leather couch": "couch",
    "chairs": "chair",
    "beds": "bed",
}


def normalize_object_text(text: str | None) -> str | None:
    if text is None:
        return None
    lowered = text.strip().lower()
    if not lowered:
        return None
    return OBJECT_ALIASES.get(lowered, lowered)


CANONICAL_OBJECTS = {
    "bag",
    "bed",
    "book",
    "bottle",
    "cabinet",
    "chair",
    "couch",
    "cup",
    "door",
    "fridge",
    "phone",
    "remote",
    "sink",
    "table",
    "vacuum",
}


def normalize_object_phrase(text: str | None) -> str | None:
    """Normalize multi-word object phrases by trying suffix candidates.

    Strips leading adjectives/descriptors while preserving compound aliases
    like 'remote control' -> 'remote'. Falls back to canonical object names.

    Examples:
        small orange cup -> cup
        black remote control -> remote
        blue water bottle -> bottle
        vacuum cleaner -> vacuum
        coffee cup -> cup
    """
    if text is None:
        return None

    lowered = text.strip().lower()
    if not lowered:
        return None

    words = lowered.split()
    for index in range(len(words)):
        candidate = " ".join(words[index:])
        normalized = normalize_object_text(candidate)
        if normalized is None:
            continue
        if normalized != candidate or normalized in CANONICAL_OBJECTS:
            return normalized

    return lowered


CANONICAL_PREDICATES = {
    "walk": "a person walking running jogging striding moving through a room doorway or hallway",
    "hold": "a person holding grasping gripping carrying clutching or having an object in their hands bag towel book phone",
    "take": "a person taking picking up grabbing collecting or removing an object from somewhere a table shelf drawer or bag",
    "put": "a person putting placing setting down or positioning an object on a table desk shelf counter or surface",
    "open": "a person opening pulling open or swinging open a door cabinet drawer window refrigerator or container",
    "close": "a person closing shutting or pushing shut a door cabinet drawer window refrigerator or container",
    "sit": "a person sitting seated settling or sitting down on a chair sofa couch seat bench or surface",
    "stand": "a person standing standing up rising or getting up from a seated position chair sofa or ground",
    "give": "a person giving handing passing delivering or offering an object to another person",
    "leave": "a person leaving exiting walking out of departing from or going away from a room doorway or space",
    "enter": "a person entering coming into walking into stepping into or arriving in a room doorway or space",
    "watch": "a person watching viewing looking at observing or staring at a television screen laptop computer or display",
    "eat": "a person eating consuming food or having a meal",
    "drink": "a person drinking sipping gulping or consuming water juice tea coffee or another beverage from a cup glass or bottle",
    "throw": "a person throwing tossing hurling flinging or launching an object ball",
    "carry": "a person carrying transporting hauling lugging or bearing an object bag box while walking or moving",
    "write": "a person writing jotting taking notes or marking on paper notebook board or document with a pen pencil or marker",
    "read": "a person reading looking through or studying a book notebook paper screen or document",
    "wash": "a person washing rinsing scrubbing or cleaning dishes hands food or another object with water in a sink",
    "clean": "a person cleaning wiping sweeping mopping vacuuming or tidying a room floor counter or surface",
    "play": "a person playing a game instrument sport or toy and interacting actively with it",
    "draw": "a person drawing sketching illustrating or making marks on paper board or notebook",
}

MANUAL_ALIASES = {
    "jog": "walk",
    "jogging": "walk",
    "walking": "walk",
    "running": "walk",
    "run": "walk",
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
    "opened": "open",
    "closing": "close",
    "closed": "close",
    "sitting": "sit",
    "sits": "sit",
    "sat": "sit",
    "standing": "stand",
    "stood": "stand",
    "entering": "enter",
    "leaving": "leave",
    "hand": "give",
    "hands": "give",
    "handing": "give",
    "giving": "give",
    "gave": "give",
    "watching": "watch",
    "eating": "eat",
    "drinking": "drink",
    "drink": "drink",
    "throwing": "throw",
    "carrying": "carry",
    "writing": "write",
    "wrote": "write",
    "reading": "read",
    "reads": "read",
    "washing": "wash",
    "washed": "wash",
    "cleaning": "clean",
    "cleaned": "clean",
    "playing": "play",
    "played": "play",
    "drawing": "draw",
    "drew": "draw",
}

_MODEL = None
_CANONICAL_NAMES = tuple(CANONICAL_PREDICATES.keys())
_CANONICAL_LABELS = tuple(CANONICAL_PREDICATES.values())
_CANONICAL_LABEL_VECTORS = None


def get_normalization_model() -> SentenceTransformer:
    global _MODEL
    if _MODEL is None:
        _MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _MODEL


def _get_canonical_label_vectors():
    global _CANONICAL_LABEL_VECTORS
    model = get_normalization_model()
    if _CANONICAL_LABEL_VECTORS is None:
        _CANONICAL_LABEL_VECTORS = model.encode(list(_CANONICAL_LABELS), convert_to_tensor=True)
    return _CANONICAL_NAMES, _CANONICAL_LABEL_VECTORS


def _nearest_canonical_predicate(text: str, threshold: float = 0.55) -> tuple[str | None, float]:
    model = get_normalization_model()
    names, label_vectors = _get_canonical_label_vectors()
    text_vector = model.encode(text, convert_to_tensor=True)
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

    if lowered in CANONICAL_PREDICATES:
        return {"predicate": lowered, "source": "manual", "score": 1.0}

    predicate, score = _nearest_canonical_predicate(lowered, threshold=threshold)
    if predicate is not None:
        return {"predicate": predicate, "source": "embedding", "score": score}

    return {"predicate": None, "source": "unmapped", "score": score}
