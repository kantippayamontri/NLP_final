# TempoLog Backend

FastAPI server for the TempoLog demo. Serves fixed videos and captions from
`test_nlp_project/` and exposes timeline/query APIs.

## Quick Start

```bash
pip install -e .
pip install -r backend/requirements.txt
PYTHONPATH=src uvicorn backend.app.main:app --reload
```

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/health` | Health check |
| GET | `/api/videos` | List available demo videos |
| GET | `/api/videos/{id}/timeline` | Action timeline for a video |
| POST | `/api/videos/{id}/query` | Run a natural-language query |

## Serving Frontend

Build the frontend first:

```bash
cd frontend && npm run build
```

Then the backend serves everything from port 8000.
