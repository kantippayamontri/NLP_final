# TempoLog — Project Overview

TempoLog turns video into searchable temporal actions.

```
Video
→ sampled frames
→ generated captions
→ cleaned captions
→ NLP parsing
→ structured action predicates
→ normalized action vocabulary
→ temporal event timeline
→ query answering / action explanation
→ optional RAG + VLM verification
→ frontend visualization
```

---

## Main Entry Points

| Entry point | File |
|---|---|
| Offline pipeline | `scripts/run_pipeline.py` |
| CLI query runner | `scripts/run_query.py` |
| Backend API | `backend/app/main.py` |
| Demo data loading | `backend/app/demo_store.py` |
| Query answering | `backend/app/query_service.py` |
| Action explanation | `backend/app/action_explainer.py` |
| Web UI | `frontend/src/App.jsx` |

---

## Stage 1 — Video Input & Frame Sampling

**`src/temolog/video_io.py`** — `sample_video_frames(video_path, fps=5)`

- Opens video with OpenCV
- Reads native FPS, computes sampling stride
- Returns list of `{frame_index, time_sec, frame}` dicts
- Raises `ValueError` if video cannot open

---

## Stage 2 — Caption Generation

**`src/temolog/captioning.py`**

Two models available:
- **BLIP** (`Salesforce/blip-image-captioning-base`) — concise captions
- **Florence-2** (`florence-community/Florence-2-base`) — richer captions

Key functions:
- `generate_captions(video_id, frames, model="florence2")` — BGR→RGB, generates text
- `load_cached_captions(path)` — loads JSON, applies `clean_caption_text`
- `save_captions(path, records)` — persists to JSON
- `clean_caption_text(text)` — strips boilerplate prefixes (`"The image shows "`, etc.)

**CaptionRecords** (`src/temolog/types.py`):
```python
CaptionRecord(video_id, frame_index, time_sec, text, model)
```

---

## Stage 3 — NLP Parsing

### Dependency Parsing — `src/temolog/logic.py`

Uses spaCy to extract:
- **subject** (`nsubj`)
- **verb**
- **object** (`dobj`, `obj`)
- **recipient** (preposition + `pobj`)
- **location** (`prep` + `pobj`)

`dep_to_logic(doc, frame_index, time_sec)` walks tokens and emits `PredicateRecord`.

`extract_predicates(text, frame_index, time_sec, method="dep")` dispatches to dep or SRL.

### SRL Parsing — `src/temolog/srl.py`

Uses Transformer model `dannashao/bert-base-uncased-finetuned-advanced-srl_arg`.

Maps:
- `ARG0` → subject
- `ARG1` → object or intransitive subject
- `ARGM-LOC`/`ARG2` → location
- `ARG2` + `to` → recipient

### Implied Actions — `src/temolog/implied_actions.py`

Rule-based detector. When "hand" appears, detects pattern `* in * hand` → `hold(subject=person, object=...)`.

### PredicateRecords (`src/temolog/types.py`):
```python
PredicateRecord(predicate, args, time_sec, frame_index, raw_predicate, normalization_source)
```

---

## Stage 4 — Normalization

**`src/temolog/normalization.py`**

Maps varied natural language to canonical vocabulary.

**Verb normalization:**
- Manual aliases: `holding→hold`, `jogging→walk`, `handing→give`, etc.
- SentenceTransformer (`all-MiniLM-L6-v2`) similarity for unknown verbs
- Embedding threshold 0.40

**Object normalization:**
- Aliases: `mug→cup`, `remote control→remote`, `vacuum cleaner→vacuum`, etc.
- Suffix matching and canonical object list

Supported canonical actions: `give, take, enter, leave, hold, walk, open, close, sit, stand, put, watch, eat, drink, throw, carry, write, read, wash, clean, play, draw`

---

## Stage 5 — Temporal Event Merging

**`src/temolog/events.py`**

Groups predicate records by `(predicate, normalized_args)`, sorts by time, merges consecutive records within `gap_threshold` (default 0.6s) into `EventSpan`.

```python
EventSpan(type, args, start_time, end_time, raw_count, ...)
```

`filter_short_events(events, min_duration=0.4)` removes short events.

### Symbolic Cache — `src/temolog/symbolic_cache.py`

Fingerprints captions (hash), caches built events to disk, returns cached events when unchanged.

---

## Stage 6 — Query Pipeline

### Query Parsing — `src/temolog/query.py`

Parses natural language into structured query pattern:
- Single-step queries: `person gives bag`
- Two-step temporal queries: `person gives bag then leaves`
- Operators: `then`, `and then`, `followed by`
- Keyword fallback for short queries

Output: `QueryPattern(steps, operator)`

### Query Routing — `src/temolog/router.py`

Decides answer strategy based on query structure:
- **symbolic** — deterministic matching on event timeline
- **structured** — Temporal RAG with evidence packets
- **rag** — raw caption retrieval + LLM

Thresholds:
```
SYMBOLIC_ROUTE_THRESHOLD = 0.60
STRUCTURED_ROUTE_THRESHOLD = 0.35
```

---

## Stage 7 — Symbolic Matching

**`src/temolog/matcher.py`**

Direct pattern matching on event timeline.

- Single-step: matches event type and arguments
- Two-step THEN: first event matched, then second event where `start_time >= first.end_time`
- Returns `MatchResult` with confidence 1.0

Best for simple, action-based queries.

---

## Stage 8 — Text-Based RAG

### Retrieval — `src/temolog/retrieval.py`

Uses Sentence-BERT for embedding-based similarity.

Retrieves:
- Captions close to query
- Event summaries
- Rolling time-window anchors

### Temporal RAG — `src/temolog/temporal_rag.py`

```
query
→ build retrieval anchors (events + captions + windows)
→ retrieve top-K anchors
→ expand anchors into evidence packets (±5s neighbor window)
→ deduplicate packets
→ rerank packets by embedding similarity
→ send top packets to text-based LLM
```

Evidence packet includes time window, nearby captions, overlapping events, rerank score.

### Text LLM Answering — `src/temolog/llm_answerer.py`

Uses OpenAI-compatible API (`gpt-4o-mini` default).

Receives:
- user query
- structured evidence text (captions, events)
- temporal context

Returns `QueryResult(route, answer, explanation, confidence, evidence)`.

---

## Stage 9 — VLM Verification

**`src/temolog/vision_fallback.py`**

Used when text-based RAG produces low-confidence answer.

### Query fallback flow (`scripts/run_query.py`):
```
symbolic match
→ structured Temporal RAG
→ if not confident + video available → VLM fallback
→ if VLM fails → raw caption RAG
```

VLM input:
- user query
- temporal evidence packet text
- sampled video frames from packet time window

VLM does NOT receive dependency parse tree directly. It receives text evidence derived from captions/events + images.

VLM model: `qwen/qwen3-vl-32b-instruct` via OpenRouter.

---

## Stage 10 — Backend

### FastAPI — `backend/app/main.py`

Endpoints:
| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Health check |
| GET | `/api/videos` | List demo videos |
| GET | `/api/videos/{id}/timeline` | Get action timeline |
| POST | `/api/videos/{id}/query` | NL query |
| POST | `/api/videos/{id}/actions/{aid}/explain` | Explain selected action |

CORS allows all origins. Serves frontend from `/frontend/dist`.

### Demo Store — `backend/app/demo_store.py`

`get_timeline(video_id)`:
```
load captions
→ build/load cached events
→ build_activity_timeline(events)
→ recheck actions (parser confidence + optional VLM)
→ return TimelineResponse
```

### Activity Timeline — `backend/app/activity_timeline.py`

Groups event spans into human-friendly activity blocks.

Maps canonical predicates to activity types. Sorts by priority and duration. Caps at max actions while preserving unique types.

### Action Recheck — `backend/app/action_recheck.py`

Noisy actions: `give`, `clean`, `draw`.

`compute_parser_confidence()` heuristic:
- Raw event count (≥5 → +0.1, single → -0.15)
- Duration (≥2s → +0.1, <0.5s → -0.1)
- Priority action type → +0.05
- Noisy action type → -0.30
- Background stand heuristic → -0.15

Status mapping:
- Confidence ≥ 0.75 → `verified`
- Confidence ≥ 0.45 → `uncertain`
- Confidence < 0.45 → `rejected`
- Noisy actions always → `uncertain`

If VLM available, noisy/uncertain actions are visually verified with sampled frames.

### Selected Action Explanation — `backend/app/action_explainer.py`

`explain_action(video_id, action_id, actions, captions, events, video_path)`:

```
find action
→ collect_action_evidence (nearby captions ±3s, overlapping events, recheck status)
→ select_action_frame_times (start/mid/end, more points for long actions)
→ if VLM available → explain_with_vlm
→ else → explain_with_text_llm or deterministic fallback
```

VLM input for explanation:
- Proposed action name
- Time range
- Text evidence lines
- Sampled video frames

VLM output parsed fields:
- `Summary`
- `Visible details`
- `Action support`: `verified|uncertain|rejected`
- `Confidence`
- `Explanation`

---

## Stage 11 — Frontend

**`frontend/src/App.jsx`** — React + Vite + Tailwind

Workflow:
```
fetch /api/videos → video list
→ user selects demo video
→ simulated processing screen
→ fetch /api/videos/{id}/timeline
→ render video player + timeline
→ user clicks action → action details panel
→ user clicks explain → POST /api/videos/{id}/actions/{aid}/explain
→ display explanation, visible details, confidence, evidence lines
```

---

## Key Data Types

All in `src/temolog/types.py`:

| Type | Purpose |
|---|---|
| `CaptionRecord` | Single frame caption (video_id, frame_index, time_sec, text, model) |
| `PredicateRecord` | Structured action from one frame (predicate, args, time_sec, source) |
| `EventSpan` | Merged temporal action window (type, args, start_time, end_time, raw_count) |
| `QueryPattern` | Parsed query with 1-2 steps and temporal operator |
| `MatchResult` | Symbolic match output (matched, windows, explanation, confidence) |
| `QueryResult` | Final answer (route, answer, explanation, confidence, evidence) |
| `RetrievalAnchor` | Searchable retrieval unit (text, time, anchor_type, score) |
| `EvidencePacket` | Temporal evidence bundle for RAG/VLM (start_time, end_time, anchor, rerank_score) |
| `TimelineAction` | Backend timeline action with recheck fields |
| `ActionExplanationResponse` | Backend explain response with visual details and action support |

---

## Text LLM vs VLM — When Each Is Used

| Scenario | Text LLM | VLM |
|---|---|---|
| Query with strong retrieval evidence | Used | Not used |
| Query with weak retrieval evidence | Tried first | Fallback if video available |
| Timeline action verification | Not used | Used for noisy/uncertain actions |
| Selected action explanation | Fallback if VLM unavailable | Used if video + API key available |
| VLM confidence too low | Used as fallback | Skipped |

The **backend routing logic**, not the text LLM itself, decides when to invoke VLM.

---

## Important Implementation Notes

1. **`scripts/run_pipeline.py:63` calls `exit()`** before Charades evaluation code, making that evaluation unreachable without removing/relocating the exit statement.

2. **Circular dependency**: `src/temolog/logic.py → src/temolog/srl.py → src/temolog/logic.py`.

3. **Caption cleanup** (`src/temolog/captioning.py`) strips visual boilerplate prefixes like `"The image shows "` at load time — cached JSON files are NOT rewritten, only in-memory text is cleaned.

4. **Symbolic event caches** (`src/temolog/symbolic_cache.py`) may rebuild if caption content changes (correct behavior since fingerprints use cleaned text).

5. **Frontend is timeline-inspector focused** — the backend has a `/query` endpoint, but no obvious NL query input was found in the frontend UI.
