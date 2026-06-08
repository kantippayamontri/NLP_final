import pytest
from httpx import ASGITransport, AsyncClient

from backend.app.main import app
from backend.app.query_service import is_activity_summary_query


@pytest.fixture
async def client():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac


@pytest.mark.anyio
async def test_health(client):
    resp = await client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["default_video_id"] == "01K8X"


@pytest.mark.anyio
async def test_list_videos(client):
    resp = await client.get("/api/videos")
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data, list)
    assert len(data) > 0
    ids = [v["id"] for v in data]
    assert "01K8X" in ids


@pytest.mark.anyio
async def test_get_timeline(client):
    resp = await client.get("/api/videos/01K8X/timeline")
    assert resp.status_code == 200
    data = resp.json()
    assert data["video_id"] == "01K8X"
    assert data["video_url"] == "/media/01K8X.mp4"
    assert len(data["actions"]) > 0


@pytest.mark.anyio
async def test_get_timeline_unknown_video(client):
    resp = await client.get("/api/videos/nonexistent_99999/timeline")
    assert resp.status_code == 404


@pytest.mark.anyio
async def test_query_empty_rejected(client):
    resp = await client.post("/api/videos/01K8X/query", json={"query": "   "})
    assert resp.status_code == 400


@pytest.mark.anyio
async def test_query_unknown_video(client):
    resp = await client.post("/api/videos/nonexistent_99999/query", json={"query": "hello"})
    assert resp.status_code == 404


def test_activity_summary_detection():
    assert is_activity_summary_query("How many activities happen in the video?") is True
    assert is_activity_summary_query("list all activities") is True
    assert is_activity_summary_query("what activities occur here") is True
    assert is_activity_summary_query("When does the person wash dishes?") is False
    assert is_activity_summary_query("who entered the room") is False
