from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

_ENV_PATH = PROJECT_ROOT / ".env"
if _ENV_PATH.exists():
    from dotenv import load_dotenv
    load_dotenv(_ENV_PATH)

TEST_PROJECT_DIR = PROJECT_ROOT / "test_nlp_project"
VIDEOS_DIR = TEST_PROJECT_DIR / "videos"
CAPTIONS_DIR = TEST_PROJECT_DIR / "captions"

FRONTEND_DIST_DIR = PROJECT_ROOT / "frontend" / "dist"
BACKEND_CACHE_DIR = PROJECT_ROOT / "backend" / "cache"

DEFAULT_VIDEO_ID = "01K8X"
DEFAULT_MODEL = "florence2"
DEFAULT_METHOD = "srl"
DEFAULT_GAP_THRESHOLD = 0.2
DEFAULT_MIN_EVENT_DURATION = 0.0
