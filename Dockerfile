# ---------------------------------------------------------------------------
# TempoLog — Multi-stage Docker build
#   Stage 1: Node 22 → build frontend static assets (Vite/React)
#   Stage 2: Python 3.12 → install backend + ML deps → serve API & frontend
# ---------------------------------------------------------------------------

# ===== Stage 1: Frontend build ==============================================
FROM node:22-slim AS frontend-builder

WORKDIR /app/frontend

COPY frontend/package.json frontend/package-lock.json* ./
RUN npm install

COPY frontend/ ./
RUN npm run build


# ===== Stage 2: Backend runtime =============================================
FROM python:3.12-slim

# System deps for OpenCV, ffmpeg, and wheel builds
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    build-essential \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies (layered for caching)
COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY backend/requirements.txt ./backend/requirements.txt

RUN pip install --no-cache-dir -e . && \
    pip install --no-cache-dir -r backend/requirements.txt

# Download spaCy model (cached in layer)
RUN python -m spacy download en_core_web_sm

# Copy backend + scripts (src already copied above for pip install -e .)
COPY backend/ ./backend/
COPY scripts/ ./scripts/

# Copy built frontend assets from Stage 1
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

# Copy demo data (videos + captions) into image.
# For frequent content changes, mount test_nlp_project/ as a volume instead.
COPY test_nlp_project/ ./test_nlp_project/

# Runtime directories (persisted via volume mounts in compose)
RUN mkdir -p backend/cache artifacts/frames

EXPOSE 8000

ENV PYTHONUNBUFFERED=1

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
