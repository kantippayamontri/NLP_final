"""Simple explicit router: decides whether a query should use the symbolic path or the RAG/LLM fallback."""

import re

from temolog.normalization import MANUAL_ALIASES

_CANONICAL_ACTIONS = {
    "sit", "stand", "hold", "walk", "take", "put", "open", "close",
    "give", "leave", "enter", "watch", "eat", "drink", "throw", "carry",
    "write", "read", "wash", "clean", "play", "draw",
}
_DETAIL_PHRASES = {"in front of", "near", "next to", "beside", "behind", "on top of", "under"}
_ACTION_TOKEN_RE = re.compile(r"[a-z']+")
_ROUTER_ACTIONS = _CANONICAL_ACTIONS | {alias for alias in MANUAL_ALIASES if " " not in alias}


def route_query(query: str) -> str:
    """Return ``"symbolic"`` for simple action questions, ``"rag"`` for detailed ones."""
    lowered = query.lower()
    tokens = set(_ACTION_TOKEN_RE.findall(lowered))
    has_canonical = bool(tokens & _ROUTER_ACTIONS)
    has_detail = any(phrase in lowered for phrase in _DETAIL_PHRASES)

    if has_detail:
        return "rag"
    if has_canonical and len(query.split()) <= 6:
        return "symbolic"
    return "rag"
