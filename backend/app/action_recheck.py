import json
import re
from pathlib import Path

from temolog.vision_fallback import _call_vlm
from temolog.vision_frames import _dedupe_times, extract_frame_at_time, image_to_data_url

from backend.app.activity_timeline import DEMO_PRIORITY_ACTIONS
from backend.app.schemas import TimelineAction

KNOWN_NOISY_ACTIONS: set[str] = {"give", "clean", "draw"}
_UNCERTAIN_RANGE = (0.45, 0.75)
_STALE_VLM_ERROR_MARKERS = (
    "ModuleNotFoundError",
    "OPENROUTER_API_KEY is not set",
    "VLM API error",
)


def compute_parser_confidence(action: TimelineAction, video_duration: float = 0.0) -> tuple[float, str]:
    score = 0.65
    reasons: list[str] = []

    dur = action.end - action.start
    count = action.raw_event_count

    if count >= 5:
        score += 0.1
    elif count >= 3:
        score += 0.05
    elif count == 1:
        score -= 0.15
        reasons.append("single event")

    if dur >= 2.0:
        score += 0.1
    elif dur >= 1.0:
        score += 0.05
    elif dur < 0.5:
        score -= 0.1
        reasons.append("short duration")

    act_type = action.activity_type
    if act_type in DEMO_PRIORITY_ACTIONS:
        score += 0.05
    if act_type in KNOWN_NOISY_ACTIONS:
        score -= 0.3
        reasons.append(f"noisy action type: {act_type}")

    if act_type == "stand" and video_duration > 0 and dur / video_duration > 0.6:
        score -= 0.15
        reasons.append("likely background")

    return (max(0.0, min(1.0, round(score, 2))), "; ".join(reasons) if reasons else "standard confidence")


def recheck_status_from_parser(parser_confidence: float, action_type: str) -> str:
    if action_type in KNOWN_NOISY_ACTIONS:
        return "uncertain"
    if parser_confidence >= _UNCERTAIN_RANGE[1]:
        return "verified"
    if parser_confidence >= _UNCERTAIN_RANGE[0]:
        return "uncertain"
    return "rejected"


def vlm_verify_action(
    video_id: str,
    video_path: Path,
    action: TimelineAction,
    *,
    frame_cache_dir: Path = Path("artifacts/frames"),
) -> tuple[str, float, str]:
    start_t = action.start
    end_t = action.end
    mid_t = (start_t + end_t) / 2.0

    frame_times = _dedupe_times([start_t, mid_t, end_t])
    frame_paths: list[Path] = []
    for t in frame_times:
        try:
            frame_paths.append(extract_frame_at_time(video_path, video_id, t, cache_dir=frame_cache_dir))
        except Exception:
            pass

    if not frame_paths:
        return ("uncertain", 0.0, "Could not extract frames from video")

    prompt = (
        f"Action: {action.activity_type}\n"
        f"Time: {action.start:.1f}s - {action.end:.1f}s\n"
        f"Caption evidence: {action.predicate}\n\n"
        "Look at the attached video frames.\n"
        "Does this segment clearly show the action described above?\n\n"
        "Format exactly:\n"
        "Status: verified|rejected|uncertain\n"
        "Confidence: 0.0-1.0\n"
        "Reason: one short sentence"
    )

    content: list[dict] = [{"type": "text", "text": prompt}]
    for fp in frame_paths:
        content.append({
            "type": "image_url",
            "image_url": {"url": image_to_data_url(fp), "detail": "high"},
        })

    raw = _call_vlm([{"role": "user", "content": content}])

    status_match = re.search(r"Status:\s*(verified|rejected|uncertain)", raw, re.IGNORECASE)
    status = status_match.group(1).lower() if status_match else "uncertain"

    conf_match = re.search(r"Confidence:\s*([01](?:\.\d+)?)", raw, re.IGNORECASE)
    confidence = max(0.0, min(1.0, float(conf_match.group(1)))) if conf_match else 0.0

    reason_match = re.search(r"Reason:\s*(.+)", raw, re.IGNORECASE)
    reason = reason_match.group(1).strip() if reason_match else raw[:120].replace("\n", " ")

    return (status, confidence, reason)


def recheck_actions(
    video_id: str,
    video_path: Path | None,
    actions: list[TimelineAction],
    *,
    video_duration: float = 0.0,
    frame_cache_dir: Path = Path("artifacts/frames"),
    use_vlm: bool = True,
) -> list[TimelineAction]:
    vlm_available = use_vlm and video_path is not None and video_path.exists()

    for action in actions:
        parser_conf, parser_reason = compute_parser_confidence(action, video_duration)
        action.parser_confidence = parser_conf

        needs_vlm = vlm_available and (
            action.activity_type in KNOWN_NOISY_ACTIONS
            or _UNCERTAIN_RANGE[0] <= parser_conf < _UNCERTAIN_RANGE[1]
        )

        if needs_vlm:
            try:
                vlm_status, vlm_conf, vlm_reason = vlm_verify_action(
                    video_id, video_path, action, frame_cache_dir=frame_cache_dir
                )
                action.recheck_status = vlm_status
                action.recheck_confidence = vlm_conf
                action.recheck_reason = vlm_reason
            except Exception:
                action.recheck_status = recheck_status_from_parser(parser_conf, action.activity_type)
                action.recheck_confidence = parser_conf
                action.recheck_reason = f"{parser_reason} (VLM unavailable)"
        else:
            action.recheck_status = recheck_status_from_parser(parser_conf, action.activity_type)
            action.recheck_confidence = parser_conf
            action.recheck_reason = parser_reason

    return actions


def _recheck_cache_path(cache_dir: Path, video_id: str) -> Path:
    return cache_dir / "recheck" / f"{video_id}.json"


def load_recheck_cache(cache_dir: Path, video_id: str) -> dict[str, dict] | None:
    path = _recheck_cache_path(cache_dir, video_id)
    if not path.exists():
        return None
    try:
        cache = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    if _contains_stale_vlm_error(cache):
        return None
    return cache


def _contains_stale_vlm_error(cache: dict[str, dict]) -> bool:
    for entry in cache.values():
        reason = str(entry.get("recheck_reason", ""))
        if any(marker in reason for marker in _STALE_VLM_ERROR_MARKERS):
            return True
    return False


def save_recheck_cache(cache_dir: Path, video_id: str, actions: list[TimelineAction]) -> None:
    path = _recheck_cache_path(cache_dir, video_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        a.id: {
            "parser_confidence": a.parser_confidence,
            "recheck_status": a.recheck_status,
            "recheck_confidence": a.recheck_confidence,
            "recheck_reason": a.recheck_reason,
        }
        for a in actions
    }
    path.write_text(json.dumps(data, indent=2))


def apply_recheck_cache(actions: list[TimelineAction], cache: dict[str, dict]) -> None:
    for a in actions:
        entry = cache.get(a.id)
        if entry is None:
            continue
        a.parser_confidence = entry.get("parser_confidence", a.parser_confidence)
        a.recheck_status = entry.get("recheck_status", a.recheck_status)
        a.recheck_confidence = entry.get("recheck_confidence", a.recheck_confidence)
        a.recheck_reason = entry.get("recheck_reason", a.recheck_reason)
