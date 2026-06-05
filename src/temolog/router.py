"""Confidence-based router: decides query routing with scored decisions."""

import re

from temolog.normalization import MANUAL_ALIASES
from temolog.types import QueryPattern, RouteDecision

_CANONICAL_ACTIONS = {
    "sit", "stand", "hold", "walk", "take", "put", "open", "close",
    "give", "leave", "enter", "watch", "eat", "drink", "throw", "carry",
    "write", "read", "wash", "clean", "play", "draw",
}
_DETAIL_PHRASES = {"in front of", "near", "next to", "beside", "behind", "on top of", "under"}
_ACTION_TOKEN_RE = re.compile(r"[a-z']+")
_ROUTER_ACTIONS = _CANONICAL_ACTIONS | {alias for alias in MANUAL_ALIASES if " " not in alias}

SYMBOLIC_ROUTE_THRESHOLD = 0.60
STRUCTURED_ROUTE_THRESHOLD = 0.35


def _score_query(pattern: QueryPattern, meta: dict[str, object]) -> tuple[float, list[str]]:
    score = 0.0
    reasons: list[str] = []

    resolved_steps = int(meta["resolved_steps"])
    total_steps = int(meta["total_steps"])

    if resolved_steps == total_steps and total_steps > 0:
        score += 0.50
        reasons.append("all query steps resolved")
    elif resolved_steps > 0:
        score += 0.30
        reasons.append("some query steps resolved")

    if meta.get("operator"):
        score += 0.15
        reasons.append("temporal operator present")

    if int(meta.get("canonical_action_tokens", 0)) > 0:
        score += 0.10
        reasons.append("canonical action tokens present")

    if meta.get("used_fallback"):
        score -= 0.20
        reasons.append("fallback extraction used")

    if meta.get("has_detail_phrase"):
        score -= 0.20
        reasons.append("detail phrase present")

    if meta.get("intent_is_open_ended"):
        score -= 0.25
        reasons.append("open-ended query intent")

    score = max(0.0, min(1.0, score))
    return score, reasons


def decide_route(query: str, pattern: QueryPattern, meta: dict[str, object]) -> RouteDecision:
    """Return a scored routing decision based on query parse quality and intent."""
    score, reasons = _score_query(pattern, meta)

    if score >= SYMBOLIC_ROUTE_THRESHOLD:
        return RouteDecision("symbolic", score, reasons, True)
    if score >= STRUCTURED_ROUTE_THRESHOLD:
        resolved_steps = int(meta["resolved_steps"])
        total_steps = int(meta["total_steps"])
        return RouteDecision("structured", score, reasons, resolved_steps == total_steps)
    return RouteDecision("rag", score, reasons, False)


def route_query(query: str) -> str:
    """Legacy keyword-based router kept for compatibility."""
    lowered = query.lower()
    tokens = set(_ACTION_TOKEN_RE.findall(lowered))
    has_canonical = bool(tokens & _ROUTER_ACTIONS)
    has_detail = any(phrase in lowered for phrase in _DETAIL_PHRASES)

    if has_detail:
        return "rag"
    if has_canonical and len(query.split()) <= 6:
        return "symbolic"
    return "rag"
