"""LLM answerer for the RAG fallback path.

Receives a user question + a small set of retrieved caption evidence and asks an
LLM to pick the best timestamp or abstain.  Only retrieved captions are ever
shown to the LLM — never the full video or full caption dataset.
"""

import os

from temolog.types import CaptionRecord, QueryResult


def _build_prompt(query: str, captions: list[CaptionRecord]) -> str:
    evidence = "\n".join(f"- {c.time_sec}s: {c.text}" for c in captions)
    return (
        f"Question: {query}\n\n"
        f"Evidence captions:\n{evidence}\n\n"
        "Based only on the evidence above, answer the question. "
        "If the evidence is not sufficient, say 'No confident answer'. "
        "Otherwise give a short answer with the best timestamp or time window. "
        "Format: Answer: <your answer>. Explanation: <one sentence why>."
    )


def _call_llm(prompt: str) -> str:
    """Call an LLM API.  Returns the raw text response or a safe fallback."""
    try:
        import openai
        client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        return response.choices[0].message.content or "No confident answer"
    except Exception:
        return "No confident answer"


def answer_from_captions(query: str, captions: list[CaptionRecord]) -> QueryResult:
    """Ask the LLM to answer *query* using only the provided *captions*."""
    prompt = _build_prompt(query, captions)
    raw = _call_llm(prompt)

    evidence = [f"{c.time_sec}s: {c.text}" for c in captions]

    if "no confident answer" in raw.lower():
        return QueryResult(
            route="rag",
            answer=None,
            explanation="LLM could not find a confident answer in the retrieved captions.",
            confidence=0.0,
            evidence=evidence,
        )

    confidence = 0.8 if any(ch.isdigit() for ch in raw) else 0.5
    answer = raw.split("Answer:")[-1].split(".")[0].strip() if "Answer:" in raw else raw.strip()
    return QueryResult(
        route="rag",
        answer=[answer],
        explanation=raw,
        confidence=confidence,
        evidence=evidence,
    )