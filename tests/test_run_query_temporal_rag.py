import importlib.util
from pathlib import Path

from temolog.types import QueryResult


def _load_run_query():
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_query.py"
    spec = importlib.util.spec_from_file_location("run_query_script", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_auto_route_structured_uses_temporal_rag(monkeypatch):
    rq = _load_run_query()
    calls = {"temporal": 0, "rag": 0, "symbolic": 0}

    monkeypatch.setattr(rq, "_get_events", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        rq,
        "run_symbolic",
        lambda *args, **kwargs: calls.__setitem__("symbolic", calls["symbolic"] + 1)
        or QueryResult("symbolic", ["bad"], "bad", 0.95, []),
    )
    monkeypatch.setattr(
        rq,
        "run_temporal_rag",
        lambda *args, **kwargs: calls.__setitem__("temporal", calls["temporal"] + 1)
        or QueryResult("structured", ["12.0-15.0s"], "ok", 0.8, []),
    )
    monkeypatch.setattr(
        rq,
        "run_rag",
        lambda *args, **kwargs: calls.__setitem__("rag", calls["rag"] + 1)
        or QueryResult("rag", ["fallback"], "fallback", 0.5, []),
    )

    result = rq.run_auto_route(
        "v1",
        [],
        "person carry bag near door",
        model="florence2",
        method="srl",
        gap_threshold=0.6,
        min_event_duration=0.4,
    )

    assert result.route == "structured"
    assert calls["temporal"] == 1
    assert calls["symbolic"] == 0
    assert calls["rag"] == 0


def test_auto_route_uses_vision_fallback_before_raw_rag(monkeypatch, tmp_path):
    rq = _load_run_query()
    calls = {"vision": 0, "rag": 0}

    monkeypatch.setattr(rq, "_get_events", lambda *args, **kwargs: [])
    monkeypatch.setattr(rq, "run_temporal_rag", lambda *args, **kwargs: QueryResult("structured", None, "weak", 0.0, []))
    monkeypatch.setattr(rq, "retrieve_temporal_packets", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        rq,
        "run_vision_fallback",
        lambda *args, **kwargs: calls.__setitem__("vision", calls["vision"] + 1)
        or QueryResult("vision_fallback", ["12.0s"], "visual", 0.8, []),
    )
    monkeypatch.setattr(
        rq,
        "run_rag",
        lambda *args, **kwargs: calls.__setitem__("rag", calls["rag"] + 1)
        or QueryResult("rag", ["fallback"], "fallback", 0.5, []),
    )

    result = rq.run_auto_route(
        "v1",
        [],
        "person hold bag",
        model="florence2",
        method="srl",
        gap_threshold=0.6,
        min_event_duration=0.4,
        video_path=tmp_path / "v1.mp4",
    )

    assert result.route == "vision_fallback"
    assert calls == {"vision": 1, "rag": 0}


def test_auto_route_skips_vision_fallback_when_no_video_path(monkeypatch):
    rq = _load_run_query()
    calls = {"vision": 0, "rag": 0}

    monkeypatch.setattr(rq, "_get_events", lambda *args, **kwargs: [])
    monkeypatch.setattr(rq, "run_temporal_rag", lambda *args, **kwargs: QueryResult("structured", None, "weak", 0.0, []))
    monkeypatch.setattr(
        rq,
        "retrieve_temporal_packets",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should not be called")),
    )
    monkeypatch.setattr(
        rq,
        "run_vision_fallback",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should not be called")),
    )
    monkeypatch.setattr(
        rq,
        "run_rag",
        lambda *args, **kwargs: calls.__setitem__("rag", calls["rag"] + 1)
        or QueryResult("rag", ["fallback"], "fallback", 0.5, []),
    )

    result = rq.run_auto_route(
        "v1",
        [],
        "person hold bag",
        model="florence2",
        method="srl",
        gap_threshold=0.6,
        min_event_duration=0.4,
        video_path=None,
    )

    assert result.route == "rag"
    assert calls == {"vision": 0, "rag": 1}
