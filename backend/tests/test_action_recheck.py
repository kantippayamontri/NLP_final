from pathlib import Path

import pytest

from backend.app.action_recheck import (
    KNOWN_NOISY_ACTIONS,
    apply_recheck_cache,
    compute_parser_confidence,
    load_recheck_cache,
    recheck_actions,
    recheck_status_from_parser,
    save_recheck_cache,
    vlm_verify_action,
)
from backend.app.schemas import TimelineAction


def _make_action(
    activity_type: str,
    start: float,
    end: float,
    raw_event_count: int = 3,
    predicate: str | None = None,
    action_id: str = "test-001",
) -> TimelineAction:
    return TimelineAction(
        id=action_id,
        name=activity_type,
        activity_type=activity_type,
        predicate=predicate or activity_type,
        args={},
        start=start,
        end=end,
        confidence=0.8,
        evidence=[],
        raw_event_count=raw_event_count,
    )


class TestComputeParserConfidence:
    def test_strong_action_verified(self):
        conf, reason = compute_parser_confidence(_make_action("wash", 10.0, 15.0, 5), 30.0)
        assert conf >= 0.75
        assert reason

    def test_single_event_low_confidence(self):
        conf, _ = compute_parser_confidence(_make_action("take", 5.0, 5.2, 1), 30.0)
        assert conf < 0.75

    def test_noisy_action_always_penalized(self):
        conf, reason = compute_parser_confidence(_make_action("draw", 21.0, 28.0, 21), 31.0)
        assert "noisy action type" in reason
        assert conf <= 0.6

    def test_stand_background_penalty(self):
        conf, reason = compute_parser_confidence(_make_action("stand", 0.0, 30.0, 152), 31.0)
        assert "likely background" in reason

    def test_short_duration_penalty(self):
        conf, reason = compute_parser_confidence(_make_action("open", 30.0, 30.4, 1), 31.0)
        assert conf < 0.65
        assert "short duration" in reason or "single event" in reason


class TestRecheckStatusFromParser:
    def test_high_verified(self):
        assert recheck_status_from_parser(0.85, "wash") == "verified"

    def test_mid_range_uncertain(self):
        assert recheck_status_from_parser(0.55, "take") == "uncertain"

    def test_low_rejected(self):
        assert recheck_status_from_parser(0.30, "open") == "rejected"

    def test_noisy_always_uncertain(self):
        assert recheck_status_from_parser(0.90, "draw") == "uncertain"
        assert recheck_status_from_parser(0.10, "clean") == "uncertain"


class TestRecheckActions:
    def test_no_video_path_uses_parser_only(self):
        actions = [
            _make_action("wash", 10.0, 15.0, 5),
            _make_action("throw", 30.0, 30.2, 1),
            _make_action("draw", 21.0, 28.0, 21),
        ]
        result = recheck_actions("test", None, actions, video_duration=31.0, use_vlm=True)
        assert result[0].recheck_status == "verified"
        assert result[1].recheck_status == "rejected"
        assert result[2].recheck_status == "uncertain"

    def test_all_actions_get_parser_confidence(self):
        actions = [_make_action("stand", 0.0, 5.0, 10)]
        result = recheck_actions("test", None, actions, video_duration=30.0, use_vlm=False)
        assert result[0].parser_confidence > 0

    def test_use_vlm_false_skips_vlm(self):
        actions = [_make_action("draw", 21.0, 28.0, 21)]
        result = recheck_actions("test", Path("/fake/video.mp4"), actions, video_duration=31.0, use_vlm=False)
        assert result[0].recheck_status in {"verified", "uncertain", "rejected"}


class TestRecheckCache:
    def test_save_and_load(self, tmp_path):
        cache_dir = tmp_path / "cache"
        actions = [
            _make_action("wash", 10.0, 15.0, 5, action_id="wash-1"),
            _make_action("stand", 0.0, 5.0, 10, action_id="stand-1"),
        ]
        actions[0].recheck_status = "verified"
        actions[0].parser_confidence = 0.85
        actions[0].recheck_reason = "strong"
        actions[1].recheck_status = "uncertain"
        actions[1].parser_confidence = 0.55
        actions[1].recheck_reason = "mid"

        save_recheck_cache(cache_dir, "test_video", actions)
        loaded = load_recheck_cache(cache_dir, "test_video")
        assert loaded is not None
        assert loaded["wash-1"]["recheck_status"] == "verified"
        assert loaded["stand-1"]["recheck_status"] == "uncertain"

    def test_apply_cache_restores_fields(self):
        actions = [
            _make_action("wash", 10.0, 15.0, 5, action_id="wash-1"),
        ]
        cache = {"wash-1": {"parser_confidence": 0.9, "recheck_status": "verified", "recheck_confidence": 0.85, "recheck_reason": "cached"}}
        apply_recheck_cache(actions, cache)
        assert actions[0].parser_confidence == 0.9
        assert actions[0].recheck_status == "verified"
        assert actions[0].recheck_confidence == 0.85
        assert actions[0].recheck_reason == "cached"

    def test_load_missing_cache(self, tmp_path):
        result = load_recheck_cache(tmp_path / "cache", "nonexistent")
        assert result is None

    def test_load_rejects_stale_vlm_infrastructure_error(self, tmp_path):
        cache_dir = tmp_path / "cache"
        cache_path = cache_dir / "recheck" / "test_video.json"
        cache_path.parent.mkdir(parents=True)
        cache_path.write_text(
            '{"draw-1": {"parser_confidence": 0.5, "recheck_status": "uncertain", '
            '"recheck_confidence": 0.0, "recheck_reason": '
            '"No confident answer: VLM API error (ModuleNotFoundError)"}}'
        )

        result = load_recheck_cache(cache_dir, "test_video")

        assert result is None


class TestVlmVerifyAction:
    def test_no_api_key_returns_uncertain(self, monkeypatch):
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        action = _make_action("draw", 21.0, 28.0, 21)
        status, conf, reason = vlm_verify_action("test", Path("/fake/video.mp4"), action)
        assert status == "uncertain"
        assert conf == 0.0

    def test_known_noisy_actions(self):
        assert "draw" in KNOWN_NOISY_ACTIONS
        assert "give" in KNOWN_NOISY_ACTIONS
        assert "clean" in KNOWN_NOISY_ACTIONS
