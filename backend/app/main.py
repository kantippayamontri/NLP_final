from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.app.config import (
    DEFAULT_VIDEO_ID,
    FRONTEND_DIST_DIR,
    VIDEOS_DIR,
)
from backend.app.action_explainer import explain_action
from backend.app.demo_store import _load_captions, get_demo_events, get_timeline, list_demo_videos, video_is_known
from backend.app.query_service import run_demo_query
from backend.app.schemas import ActionExplanationResponse, HealthResponse, QueryRequest, QueryResponse, TimelineResponse, VideoSummary

app = FastAPI(title="TempoLog Backend", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/media", StaticFiles(directory=str(VIDEOS_DIR)), name="media")


@app.get("/api/health", response_model=HealthResponse)
async def health():
    return HealthResponse(status="ok", default_video_id=DEFAULT_VIDEO_ID)


@app.get("/api/videos", response_model=list[VideoSummary])
async def api_videos():
    return list_demo_videos()


@app.get("/api/videos/{video_id}/timeline", response_model=TimelineResponse)
async def api_timeline(video_id: str):
    if not video_is_known(video_id):
        raise HTTPException(status_code=404, detail=f"Unknown video: {video_id}")
    return get_timeline(video_id)


@app.post("/api/videos/{video_id}/query", response_model=QueryResponse)
async def api_query(video_id: str, body: QueryRequest):
    if not video_is_known(video_id):
        raise HTTPException(status_code=404, detail=f"Unknown video: {video_id}")
    if not body.query.strip():
        raise HTTPException(status_code=400, detail="Query must not be empty")
    return run_demo_query(video_id, body.query.strip())


@app.post("/api/videos/{video_id}/actions/{action_id}/explain", response_model=ActionExplanationResponse)
async def api_explain_action(video_id: str, action_id: str):
    if not video_is_known(video_id):
        raise HTTPException(status_code=404, detail=f"Unknown video: {video_id}")

    timeline = get_timeline(video_id)
    captions = _load_captions(video_id)
    events = get_demo_events(video_id)

    video_path = VIDEOS_DIR / f"{video_id}.mp4"
    if not video_path.exists():
        video_path = None

    try:
        return explain_action(
            video_id,
            action_id,
            timeline.actions,
            captions,
            events,
            video_path=video_path,
        )
    except ValueError:
        raise HTTPException(status_code=404, detail=f"Unknown action: {action_id}")


if FRONTEND_DIST_DIR.exists() and (FRONTEND_DIST_DIR / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST_DIR / "assets")), name="assets")


@app.get("/{full_path:path}")
async def serve_frontend(full_path: str):
    if FRONTEND_DIST_DIR.exists():
        file_path = FRONTEND_DIST_DIR / full_path
        if file_path.is_file():
            return FileResponse(str(file_path))
    index = FRONTEND_DIST_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"message": "Frontend not built. Run: cd frontend && npm run build"}
