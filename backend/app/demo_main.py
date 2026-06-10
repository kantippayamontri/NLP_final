from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.app.config import DEFAULT_VIDEO_ID, FRONTEND_DIST_DIR, VIDEOS_DIR
from backend.app.demo_cache import (
    CacheMissingError,
    cached_video_exists,
    get_cached_action_explanation,
    get_cached_timeline,
    list_cached_videos,
)
from backend.app.schemas import (
    ActionExplanationResponse,
    HealthResponse,
    TimelineResponse,
    VideoSummary,
)

app = FastAPI(title="TempoLog Demo Backend", version="0.1.0")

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
    try:
        return list_cached_videos()
    except CacheMissingError as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/videos/{video_id}/timeline", response_model=TimelineResponse)
async def api_timeline(video_id: str):
    if not cached_video_exists(video_id):
        raise HTTPException(status_code=404, detail=f"Unknown video: {video_id}")
    try:
        return get_cached_timeline(video_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post(
    "/api/videos/{video_id}/actions/{action_id}/explain",
    response_model=ActionExplanationResponse,
)
async def api_explain_action(video_id: str, action_id: str):
    if not cached_video_exists(video_id):
        raise HTTPException(status_code=404, detail=f"Unknown video: {video_id}")
    try:
        return get_cached_action_explanation(video_id, action_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Unknown action: {action_id}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ---------- frontend static serving ----------

if FRONTEND_DIST_DIR.exists() and (FRONTEND_DIST_DIR / "assets").is_dir():
    app.mount(
        "/assets",
        StaticFiles(directory=str(FRONTEND_DIST_DIR / "assets")),
        name="assets",
    )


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
