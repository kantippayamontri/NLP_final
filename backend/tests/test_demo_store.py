from backend.app.demo_store import list_demo_videos, get_timeline, video_is_known


def test_discover_paired_videos():
    videos = list_demo_videos()
    assert len(videos) > 0
    ids = {v.id for v in videos}
    assert "01K8X" in ids
    for v in videos:
        assert v.video_url.startswith("/media/")
        assert v.caption_count > 0
        assert v.duration > 0
        assert v.caption_model == "florence2"


def test_default_video_known():
    assert video_is_known("01K8X") is True


def test_unknown_video_not_known():
    assert video_is_known("nonexistent_99999") is False


def test_get_timeline_01k8x():
    timeline = get_timeline("01K8X")
    assert timeline.video_id == "01K8X"
    assert timeline.video_url == "/media/01K8X.mp4"
    assert timeline.duration > 0
    assert len(timeline.actions) > 0
    for action in timeline.actions:
        assert action.id
        assert action.name
        assert action.predicate
        assert isinstance(action.args, dict)
        assert action.start <= action.end
        assert 0.0 <= action.confidence <= 1.0
        assert len(action.evidence) > 0


def test_get_timeline_results_consistent():
    t1 = get_timeline("01K8X")
    t2 = get_timeline("01K8X")
    assert len(t1.actions) == len(t2.actions)
    assert [a.id for a in t1.actions] == [a.id for a in t2.actions]
