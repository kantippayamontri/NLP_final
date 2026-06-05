"""Simple explicit router: decides whether a query should use the symbolic path or the RAG/LLM fallback."""

_CANONICAL_ACTIONS = {
    "sit", "stand", "hold", "walk", "take", "put", "open", "close",
    "give", "leave", "enter", "watch", "eat", "drink", "throw", "carry",
    "write", "read", "wash", "clean", "play", "draw",
}
_DETAIL_PHRASES = {"in front of", "near", "next to", "beside", "behind", "on top of", "under"}


def route_query(query: str) -> str:
    """Return ``"symbolic"`` for simple action questions, ``"rag"`` for detailed ones."""
    lowered = query.lower()
    has_canonical = any(action in lowered for action in _CANONICAL_ACTIONS)
    has_detail = any(phrase in lowered for phrase in _DETAIL_PHRASES)

    if has_detail:
        return "rag"
    if has_canonical and len(query.split()) <= 6:
        return "symbolic"
    return "rag"
