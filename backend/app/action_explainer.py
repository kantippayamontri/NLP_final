import os
import re
from pathlib import Path

from temolog.vision_fallback import _call_vlm
from temolog.vision_frames import _dedupe_times, extract_frame_at_time, image_to_data_url
from temolog.types import CaptionRecord, EventSpan

from backend.app.schemas import ActionExplanationResponse, TimelineAction

_NOISY_ACTIONS = {"give", "draw", "clean"}
_DEFAULT_NEIGHBOR_SECONDS = 3.0


def find_action(actions: list[TimelineAction], action_id: str) -> TimelineAction | None:
    for a in actions:
        if a.id == action_id:
            return a
    return None


def collect_action_evidence(
    action: TimelineAction,
    captions: list[CaptionRecord],
    events: list[EventSpan],
    *,
    neighbor_seconds: float = _DEFAULT_NEIGHBOR_SECONDS,
) -> list[str]:
    lines: list[str] = list(action.evidence) if action.evidence else []

    window_start = max(0.0, action.start - neighbor_seconds)
    window_end = action.end + neighbor_seconds

    nearby_captions = [
        c for c in captions
        if window_start <= c.time_sec <= window_end
    ]
    nearby_captions.sort(key=lambda c: abs(c.time_sec - (action.start + action.end) / 2.0))
    for c in nearby_captions[:10]:
        lines.append(f"{c.time_sec:.1f}s caption: {c.text}")

    overlapping_events = [
        e for e in events
        if max(action.start, e.start_time) <= min(action.end, e.end_time)
    ]
    overlapping_events.sort(key=lambda e: e.start_time)
    for e in overlapping_events[:10]:
        args_str = ", ".join(f"{k}={v}" for k, v in sorted(e.args.items()))
        lines.append(f"Event: {e.type}({args_str}), {e.start_time:.1f}-{e.end_time:.1f}s")

    if action.recheck_status:
        lines.append(
            f"Recheck: {action.recheck_status} "
            f"(confidence={action.recheck_confidence:.2f}) "
            f"reason={action.recheck_reason}"
        )

    return lines


def select_action_frame_times(action: TimelineAction, *, max_frames: int = 5) -> list[float]:
    dur = action.end - action.start
    start = action.start
    end = action.end
    mid = (start + end) / 2.0

    if dur < 2.0:
        candidates = [start, mid, end]
    elif dur <= 8.0:
        candidates = [start, mid, end]
    else:
        candidates = [start, start + dur * 0.25, mid, start + dur * 0.75, end]

    return _dedupe_times(candidates)[:max_frames]


def should_use_vlm(action: TimelineAction, evidence: list[str]) -> bool:
    if action.activity_type in _NOISY_ACTIONS:
        return True
    if action.recheck_status != "verified":
        return True
    return False


def _build_text_llm_prompt(action: TimelineAction, evidence_lines: list[str]) -> str:
    evidence = "\n".join(f"- {line}" for line in evidence_lines) or "- None"
    return (
        f"You explain one selected video timeline action.\n\n"
        f"Use only the provided evidence. "
        f"Do not invent objects, locations, or intentions.\n"
        f"If evidence is weak, say the action is uncertain.\n\n"
        f"Action: {action.activity_type}\n"
        f"Time: {action.start:.1f}-{action.end:.1f}s\n"
        f"Evidence:\n{evidence}\n\n"
        f"Return exactly:\n"
        f"Summary: <one natural sentence>\n"
        f"Confidence: <0.0-1.0>\n"
        f"Explanation: <one short reason>"
    )


def _build_vlm_prompt(action: TimelineAction, evidence_lines: list[str]) -> str:
    evidence = "\n".join(f"- {line}" for line in evidence_lines) or "- None"
    return (
        f"These frames are sampled from one selected action segment.\n\n"
        f"Proposed action: {action.activity_type}\n"
        f"Time range: {action.start:.1f}-{action.end:.1f}s\n"
        f"Text evidence:\n{evidence}\n\n"
        f"Describe what the person is doing using only visible evidence.\n"
        f"Mention object/location only if visible.\n"
        f"If proposed action is not visible, say the action is uncertain.\n\n"
        f"Return exactly:\n"
        f"Summary: <one natural sentence>\n"
        f"Confidence: <0.0-1.0>\n"
        f"Explanation: <one short reason>"
    )


def _parse_model_output(raw: str) -> tuple[str, float, str]:
    summary_match = re.search(r"Summary:\s*(.+)", raw, re.IGNORECASE)
    summary = summary_match.group(1).strip() if summary_match else raw[:200]

    conf_match = re.search(r"Confidence:\s*([01](?:\.\d+)?)", raw, re.IGNORECASE)
    confidence = max(0.0, min(1.0, float(conf_match.group(1)))) if conf_match else 0.5

    expl_match = re.search(r"Explanation:\s*(.+)", raw, re.IGNORECASE)
    explanation = expl_match.group(1).strip() if expl_match else raw[:200]

    return (summary, confidence, explanation)


def _call_text_llm(prompt: str) -> str:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return ""

    try:
        import openai

        base_url = os.environ.get("OPENAI_BASE_URL")
        model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

        client_kwargs = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url
        client = openai.OpenAI(**client_kwargs)
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        return response.choices[0].message.content or ""
    except Exception:
        return ""


def explain_with_text_llm(action: TimelineAction, evidence: list[str]) -> tuple[str, float, str]:
    prompt = _build_text_llm_prompt(action, evidence)
    raw = _call_text_llm(prompt)

    if not raw:
        summary = (
            f"The selected segment is labeled as '{action.activity_type}' "
            f"from {action.start:.1f}s to {action.end:.1f}s."
        )
        confidence = action.recheck_confidence or action.parser_confidence or 0.5
        explanation = f"Deterministic fallback using parser evidence ({len(evidence)} lines)."
        return (summary, confidence, explanation)

    return _parse_model_output(raw)


def explain_with_vlm(
    video_id: str,
    video_path: Path,
    action: TimelineAction,
    evidence: list[str],
    frame_times: list[float],
) -> tuple[str, float, str]:
    frame_paths: list[Path] = []
    for t in frame_times:
        try:
            frame_paths.append(extract_frame_at_time(video_path, video_id, t))
        except Exception:
            pass

    if not frame_paths:
        return ("", 0.0, "No frames could be extracted for this action.")

    prompt = _build_vlm_prompt(action, evidence)
    content: list[dict] = [{"type": "text", "text": prompt}]
    for fp in frame_paths:
        content.append({
            "type": "image_url",
            "image_url": {"url": image_to_data_url(fp), "detail": "high"},
        })

    raw = _call_vlm([{"role": "user", "content": content}])
    if raw.startswith("No confident answer"):
        return ("", 0.0, raw)

    return _parse_model_output(raw)


def explain_action(
    video_id: str,
    action_id: str,
    actions: list[TimelineAction],
    captions: list[CaptionRecord],
    events: list[EventSpan],
    *,
    video_path: Path | None = None,
) -> ActionExplanationResponse:
    action = find_action(actions, action_id)
    if action is None:
        raise ValueError(f"Unknown action: {action_id}")

    evidence = collect_action_evidence(action, captions, events)
    frame_times = select_action_frame_times(action)

    if should_use_vlm(action, evidence) and video_path is not None and video_path.exists():
        summary, confidence, explanation = explain_with_vlm(
            video_id, video_path, action, evidence, frame_times
        )
        if confidence <= 0.0:
            summary, confidence, explanation = explain_with_text_llm(action, evidence)
            source = "text_llm"
        else:
            source = "vlm"
    else:
        summary, confidence, explanation = explain_with_text_llm(action, evidence)
        source = "text_llm"

    return ActionExplanationResponse(
        action_id=action.id,
        activity_type=action.activity_type,
        time_range=f"{action.start:.1f}-{action.end:.1f}s",
        summary=summary,
        confidence=round(confidence, 2),
        source=source,
        frame_times=[round(t, 1) for t in frame_times],
        evidence=evidence,
        explanation=explanation,
    )
