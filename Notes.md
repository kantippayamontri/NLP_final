# TempoLog Pipeline — Improvement Notes (2026-06-03)

## Baseline Performance

| Model | Predicates | Matched GT | Match Rate | Videos |
|-------|-----------|------------|------------|--------|
| BLIP | ~3-4/video | 3/44 | 6.8% | 10 |
| Florence-2 | ~6-8/video | 2/32 | 6.3% | 7 |

Florence-2 produces ~2x more predicates per video but yields similar match rates.

## Root Causes Identified

1. **Charades label → predicate mapping failed for most labels.** SBERT threshold (0.55) was too strict for multi-word Charades labels. E.g. "Walking through a doorway" → score 0.49 → mapped to None (should map to "walk").

2. **Single word lemmas scored poorly against canonical descriptions.** SpaCy lemmatized gerunds correctly ("walking" → "walk"), but the bare lemma scored below the 0.55 SBERT threshold against rich canonical descriptions.

3. **Canonical predicate descriptions were too narrow.** Single-phrase descriptions like "person holding an object" missed common surface forms (grasping, gripping, carrying).

## Improvements Applied (2026-06-03)

### 1. Core Verb Extraction from Charades Labels

**File:** `src/temolog/charades.py`

Extract the main action verb from multi-word Charades labels via spaCy before SBERT mapping. Skips auxiliary verbs ("is", "was").

```
"Walking through a doorway"    → extract "walk"  → SBERT match against canonical
"A person is throwing a ball"  → extract "throw" → SBERT match against canonical
"Closing a refrigerator"       → extract "close" → SBERT match against canonical
```

**Result:** 19/21 (90%) Charades labels now map to canonical predicates (up from ~20%).

### 2. Lowered SBERT Fallback Threshold in dep_to_logic

**File:** `src/temolog/logic.py`

Reduced threshold from 0.55 → 0.40 on both `normalize_action_text()` calls inside `dep_to_logic()`. Captions that contain verbs with moderate SBERT similarity now produce predicates that were previously discarded.

### 3. Richer Canonical Predicate Descriptions

**File:** `src/temolog/normalization.py`

Expanded each canonical predicate description from short phrases to multi-word synonym-rich descriptions:

```
Before: "walk":  "person walking"
After:  "walk":  "a person walking running jogging striding moving through a room doorway or hallway"

Before: "hold":  "person holding an object"
After:  "hold":  "a person holding grasping gripping carrying clutching or having an object in their hands bag towel book phone"
```

Added `CANONICAL_PREDICATES` self-check in `normalize_action_text()` — bare lemmas matching a canonical predicate name are accepted with score 1.0.

### 4. Additional Manual Aliases

**File:** `src/temolog/normalization.py`

Added missing gerund forms and synonyms:
- `"running"`, `"run"` → `"walk"`
- `"entering"` → `"enter"`
- `"leaving"` → `"leave"`  
- `"giving"` → `"give"`

## Overall Architecture

```
Video → Florence-2/BLIP captions → spaCy dep parse → PredicateRecord
                                                      ↓
                                            normalize_action_text
                                            (manual → SBERT → unmapped)
                                                      ↓
                                            EventSpan merge
                                                      ↓
Query → parse_query → match_pattern → symbolic result
                ↓ (unknown verb)
           RAG fallback (GPT-4o-mini)

Charades GT → _extract_main_verb → normalize_action_text → evaluate alignment
```

## BLIP vs Florence-2 Benchmark (After Improvements)

10 videos × 2 models. GT alignment: temporal overlap between extracted events and Charades ground-truth annotations.

### Alignment Scores

| Video | BLIP | Florence-2 |
|-------|------|------------|
| 001YG | 3/5 (60%) | 4/5 (80%) |
| 003WS | 0/0 | 0/0 |
| 00NN7 | 3/6 (50%) | 3/6 (50%) |
| 00ZCA | 0/7 (0%) | 1/7 (14%) |
| 013SD | 1/3 (33%) | 2/3 (67%) |
| 01O27 | 0/3 (0%) | 1/3 (33%) |
| 01K8X | 1/5 (20%) | 2/5 (40%) |
| 00HFP | 0/3 (0%) | 1/3 (33%) |
| 00MFE | 1/3 (33%) | 2/3 (67%) |
| 015XE | 0/0 | 0/0 |
| **Total** | **9/35 (25.7%)** | **16/35 (45.7%)** |

### Throughput Comparison

| Metric | BLIP | Florence-2 |
|--------|------|------------|
| Predicates/video (avg) | 50.0 | 99.4 (~2x) |
| Events/video (avg) | 10.4 | 59.8 (~6x) |
| Event types found | hold, open, sit, stand, take, walk | hold, open, sit, stand, take, walk, close |

### Key Takeaways

- **Florence-2 delivers ~1.8x better accuracy** than BLIP (45.7% vs 25.7%)
- Florence-2 generates **~2x more predicates** and **~6x more events** per video
- Florence-2 captures richer action vocabulary — finds `close` and `walk` events that BLIP misses
- 2 of 10 videos (003WS, 015XE) had 0 GT predicates — these Charades labels don't map to any canonical predicate in our 15-predicate set
- **Baseline before improvements: ~6%**. After improvements: **25.7% (BLIP), 45.7% (Florence-2)** — a ~4-8x improvement

## Key Innovation Points for Presentation

- **Hybrid router**: deterministic symbolic matching (15 canonical predicates) + GPT-4o-mini RAG fallback for scene-queries
- **Three-layer normalization**: manual aliases → SBERT embedding (0.40 threshold) → unmapped
- **Florence-2 integration**: richer captions than BLIP via `<MORE_DETAILED_CAPTION>` task prompt  
- **Auto-mapped evaluation**: Charades 157-class labels automatically mapped to canonical predicates via SBERT without manual labeling

## DEP vs SRL Extraction Benchmark (2026-06-04)

Benchmark of two predicate extraction methods on the same Florence-2 captions across 10 cached videos.

**Script:** `scripts/benchmark_methods.py`

### Results (10 videos, Florence-2 captions)

| Method | Preds | Events | Matched/Total | Match% | Time |
|--------|-------|--------|---------------|--------|------|
| **dep** (spaCy dep-tree) | 2,038 | 1,178 | 16/46 | 34.8% | 181.6s |
| **srl** (HF BERT-SRL) | 2,942 | 2,391 | 21/46 | **45.7%** | 361.0s |

### Per-Video Breakdown

| Video   | dep Preds | dep Match | srl Preds | srl Match |
|---------|-----------|-----------|-----------|-----------|
| 001YG   | 71        | 4/6       | 76        | 4/6       |
| 003WS   | 363       | 0/0       | 438       | 0/0       |
| 00NN7   | 164       | 3/9       | 203       | 4/9       |
| 00ZCA   | 377       | 1/8       | 623       | 2/8       |
| 013SD   | 69        | 2/4       | 100       | 2/4       |
| 01O27   | 286       | 1/4       | 337       | 1/4       |
| 01K8X   | 186       | 2/7       | 294       | 3/7       |
| 00HFP   | 231       | 1/3       | 345       | 2/3       |
| 00MFE   | 119       | 2/5       | 221       | 3/5       |
| 015XE   | 172       | 0/0       | 305       | 0/0       |

### Key Takeaways

- **SRL wins +31% relative accuracy** (45.7% vs 34.8%) on Florence-2 captions
- SRL extracts **~44% more predicates** but produces **~2x more events** — weaker merging due to argument-level distinctions creating non-consecutive predicates
- SRL takes **~2x runtime** (BERT pipeline per caption vs spaCy dep-tree)
- 2 videos (003WS, 015XE) have 0 GT predicates despite large caption volumes — their Charades labels don't map to canonical predicates
 - SRL improves on 4 videos (00NN7, 00ZCA, 01K8X, 00HFP), ties on 3, never loses

## Multi-Sentence Caption Merging (2026-06-04)

### Problem

Florence-2 generates multi-sentence captions (e.g. "A boy is sitting at a table. He is holding a pen."). Each sentence produces predicates at the same timestamp:

```
frame 0: sit(boy) + hold(he, pen)    ← interleaved at same time
frame 1: sit(boy) + hold(he, pen)
frame 2: sit(boy) + hold(he, pen)
```

The original linear-scan merger (consecutive same-type merge) broke on interleaved sequences — every other predicate was a different type, so nothing merged. Result: 60+ tiny 0.0s spans instead of 2 clean events.

### Solution: Group-By + Gap Threshold

**File:** `src/temolog/events.py`

`merge_predicates_to_events()` rewritten in three stages:

1. **Group by (predicate, normalized args)** — `defaultdict` groups all `sit(boy)` together, all `hold(he,pen)` together, before any scanning. Interleaving is irrelevant.
2. **Gap threshold** — within each group, consecutive records ≤ `gap_threshold` seconds apart merge into one `EventSpan`. Default: 0.6s (= 3 frames at 5 FPS). Configurable via `--gap-threshold` CLI flag on all scripts.
3. **Sort by start time** — final events sorted for output.

### Subject Normalization

Florence-2 refers to the same person with different nouns across frames: "boy", "man", "he". Without normalization, `sit(boy)` and `sit(man)` are different groups → never merge.

**File:** `src/temolog/events.py`

`_HUMAN_SUBJECTS` frozenset (17 variants: he, she, they, man, men, woman, women, boy, girl, person, people, child, kid, student, teacher, figure, someone, somebody). All map to `"person"` via `_normalize_subject()`.

Applied at two levels:
- **Group key** — `_key()` normalizes subjects before hashing → `sit(boy)`, `sit(man)`, `sit(he)` all group as `sit(person)`
- **EventSpan args** — stored normalized → `{'subject': 'person'}` in every event
- **Query args** — `_normalize_step()` in `query.py` also normalizes → query "boy sits" produces `sit(person)` for exact matching

### SRL Argument Lemmatization

**File:** `src/temolog/srl.py`

The HuggingFace SRL pipeline returns raw BERT wordpiece tokens ("eyes", "books", "doors"). The dep-tree path (`logic.py`) already lemmatized via spaCy's `.lemma_`. Added `_lemmatize()` to SRL path:

```
ARG1: "eyes"  → spaCy doc lookup → lemma "eye"
ARG1: "books" → spaCy doc lookup → lemma "book"
```

All five SRL arg types (ARG0, ARG1, ARGM-LOC, ARG2) use lemmatized forms. User queries "eye" or "eyes" — both lemmatize to "eye" via dep-tree parsing → exact match with SRL-extracted events.

### Gap Threshold CLI

All scripts expose `--gap-threshold` (default: 0.6s):

| Script | Flag |
|--------|------|
| `run_pipeline.py` | `--gap-threshold 2.0` |
| `run_query.py` | `--gap-threshold 2.0` |
| `benchmark_methods.py` | `--gap-threshold 2.0` |
| `benchmark_models.py` | `--gap-threshold 2.0` |

Increase for broader merging (Florence-2 sporadic mentions), decrease for tighter segmentation.

## Temporal Hierarchical Hybrid RAG Upgrade (2026-06-06)

### Problem Before This Upgrade

The original hybrid system had two main answer paths:

```
Query → symbolic matcher → exact event answer
      ↘ raw caption RAG → top captions → LLM answer
```

This worked for clean symbolic queries, but failed often when the symbolic path missed and the raw caption RAG evidence was too thin.

Example failure pattern:

```
Query: "when hold cup"

Retrieved captions may contain:
"28.6s: ... holding a cup of coffee in his hand ..."

But if the LLM call fails, abstains, or receives weak context:
Answer: None
Explanation: No confident answer
```

The issue was not always retrieval. Sometimes retrieval found the right caption, but the system did not build strong temporal evidence around it.

### Root Causes Before Upgrade

1. **Raw caption RAG used isolated captions only.**
   - It retrieved top caption lines but did not include nearby temporal context.
   - One frame caption might mention the object, while neighboring captions explain the action.

2. **Structured event retrieval was too shallow.**
   - Events could be retrieved as text summaries, but the system did not expand around the event's time range.
   - It lacked a richer evidence packet combining event + surrounding captions.

3. **Symbolic exact matching was brittle.**
   - If predicate extraction missed `hold(person, cup)`, exact matching failed.
   - Natural caption wording like "cup in his hand" may imply holding but not extract a clean `hold` predicate.

4. **LLM prompt had limited evidence structure.**
   - The LLM received caption lines or event lines, but not a clear temporal packet with anchor, events, and captions together.

### Tasks Implemented

| Task | File(s) | Improvement |
|------|---------|-------------|
| Task 1: Add Retrieval Types | `src/temolog/types.py` | Added `RetrievalAnchor` and `EvidencePacket` dataclasses to represent temporal RAG evidence. |
| Task 2: Build Retrieval Anchors | `src/temolog/retrieval.py`, `tests/test_retrieval.py` | Added caption anchors, event anchors, rolling window anchors, and dense anchor retrieval. |
| Task 3: Add Temporal Packet Builder | `src/temolog/temporal_rag.py`, `tests/test_temporal_rag.py` | Added temporal packet expansion: retrieved anchors become packets with nearby captions and nearby events. |
| Task 4: Add Packet-Aware LLM Answering | `src/temolog/llm_answerer.py`, `tests/test_llm_answerer.py` | Added packet-based prompt and `answer_from_packets()` so LLM sees structured temporal evidence. |
| Task 5: Integrate Temporal RAG in Query Runner | `scripts/run_query.py`, `tests/test_run_query_temporal_rag.py` | Replaced old structured fallback with Temporal RAG inside `run_auto_route()`. |
| Task 6: Regression Verification | tests | Verified temporal RAG, retrieval, LLM answering, and query-runner integration. |

### Architecture Before vs After

#### Before

```
Video → captions → predicates → events
                         ↓
Query → parse_query → symbolic matcher
                         ↓ miss
                  retrieve top captions
                         ↓
                       LLM
                         ↓
                      answer / none
```

#### After

```
Video → captions → predicates → events
                         ↓
Query → analyze_query → router
                         ↓
        ┌────────────────┼────────────────┐
        ↓                ↓                ↓
  symbolic exact   temporal RAG      raw caption RAG
        ↓                ↓                ↓
   exact answer   anchors → packets  top captions
                         ↓                ↓
                  packet reranking        ↓
                         ↓                ↓
                  packet-aware LLM ←──────┘
                         ↓
                       answer
```

### What Changed Conceptually

The system no longer treats RAG as only "retrieve a few captions and ask LLM." It now builds a richer temporal context first.

New Temporal RAG flow:

```
query
  → build retrieval anchors
      - event anchors
      - caption anchors
      - rolling window anchors
  → retrieve top anchors
  → expand each anchor into temporal evidence packet
      - anchor text
      - nearby EventSpan summaries
      - nearby caption lines
  → rerank packets
  → LLM answers from best packets
```

### Evidence Packet Example

Before, LLM might see only isolated captions:

```
28.6s: The boy is holding a cup of coffee in his hand.
```

After, LLM can receive a packet like:

```
Packet: 23.6-33.6s
Anchor: caption | 28.6s | The boy is holding a cup of coffee in his hand.

Events:
- 28.2-28.8s | hold | subject=person | object=cup

Captions:
- 23.0s: cup of coffee on the table
- 24.2s: cup of coffee on the table
- 28.2s: cup of coffee in his hand
- 28.6s: holding a cup of coffee in his hand
```

This gives the LLM stronger grounding than a single caption line.

### Before vs After Summary

| Area | Before | After |
|------|--------|-------|
| Retrieval unit | Individual captions or event summaries | Captions + events + rolling windows |
| Temporal context | Minimal | Expands around anchor time with nearby evidence |
| Structured fallback | Event-summary retrieval only | Full temporal evidence packet retrieval |
| LLM evidence | Flat caption/event lines | Packet prompt with anchor, events, captions |
| Robustness when symbolic fails | Weak | Stronger fallback before raw RAG |
| Presentation story | Hybrid symbolic + RAG | Temporal Hierarchical Hybrid RAG |

### Main Benefit

The upgrade reduces `No confident answer` cases where the evidence exists but is spread across nearby frames or split between symbolic events and caption text.

Key improvement:

```
Before: retrieve evidence line → ask LLM
After: retrieve anchor → gather temporal neighborhood → rerank packet → ask LLM
```

### Presentation Slide Takeaway

**Before:** TempoLog had symbolic matching plus simple caption RAG fallback.

**After:** TempoLog uses a Temporal Hierarchical Hybrid RAG fallback that retrieves event/caption/window anchors, expands them into time-grounded evidence packets, reranks them, and sends structured packets to the LLM.

One-slide version:

```
Symbolic match is precise but brittle.
Raw caption RAG is flexible but thin.
Temporal RAG bridges them by retrieving time-grounded packets:

event + nearby captions + rolling window context → better LLM evidence.
```

## Logic Extraction v2 — Object Normalization + Implied Actions (2026-06-06)

### Problem Before This Upgrade

Symbolic extraction from captions was fragile in three ways:

1. **Object vocabulary mismatch.** Captions used synonyms (`mug`, `coffee cup`, `remote control`) but the system stored raw tokens. Query `hold mug` → `hold(object=mug)`, event `hold(object=cup)` → no match.

2. **Implied actions invisible to parser.** Captions like `"cup of coffee in his hand"` mean `hold(person, cup)` but dependency/SRL parsers only extract explicit verbs (`sit`, `show`), missing the implied hold.

3. **Short queries unusable.** `"when hold cup"` is ungrammatical — dependency parser returns empty records. `"open door"` parsed `open` as adjective, not verb.

### Root Causes Before Upgrade

- No object normalization layer — `mug` ≠ `cup`, `remote control` ≠ `remote`.
- spaCy/SRL only extract syntactic predicates, not semantically implied ones.
- Query parser required grammatical input; keyword-style queries failed.
- Multi-word objects (`remote control`, `coffee cup`) split into individual tokens.

### Tasks Implemented

| Task | File(s) | Improvement |
|------|---------|-------------|
| Task 1: Add Object Normalization | `src/temolog/normalization.py`, `tests/test_normalization.py` | Added `OBJECT_ALIASES` dict (mug→cup, remote control→remote, backpack→bag, fridge etc.) and `normalize_object_text()`. Aliases built from demo captions in `test_nlp_project/captions/`. |
| Task 2: Apply Normalization In Extraction + Query | `src/temolog/logic.py`, `src/temolog/srl.py`, `src/temolog/query.py`, tests | Object args normalized consistently: `dep_to_logic`, `srl_to_logic`, `_extract_fallback`, `_normalize_step`. Added `_extended_dobj_text()` for multi-word direct objects (`remote control`). |
| Task 3: Add Implied Hold Extraction | `src/temolog/implied_actions.py`, `tests/test_implied_actions.py` | High-precision rule: detect `... in ... hand` pattern → infer `hold(person, object)`. Requires literal `in` between object and hand. Rejects `near hand`, `with hand`, `on table`. |
| Task 4: Integrate Implied Predicates | `src/temolog/logic.py`, `tests/test_logic.py` | `extract_predicates()` now runs explicit (dep/SRL) + implied, then `_dedupe_predicates()`. |
| Task 5: Improve Keyword Query Fallback | `src/temolog/query.py`, `tests/test_query.py` | Added `_extract_keyword_query()` for short ungrammatical queries. Gated: `object` only for `OBJECT_PREDICATES`, `location` for `LOCATION_PREDICATES`. |
| Task 6: End-To-End Demo Regression | `tests/test_logical_extraction_demo.py` | Full pipeline test: demo caption → predicates → events → query match. |

### Architecture Before vs After

#### Before

```
Caption → dep/SRL → PredicateRecord
                         ↓
Query → parse_query → match_pattern → answer / miss
```

#### After

```
Caption → dep/SRL → explicit PredicateRecord
             + implied actions → inferred PredicateRecord
                         ↓
                    normalize objects (both paths)
                         ↓
                    dedupe_predicates
                         ↓
Query → parse_query → normalize objects → keyword fallback
                         ↓
                   match_pattern → answer / temporal RAG
```

### What Changed Conceptually

```
Before:
  "A boy has a mug in his hand." → sit(boy) or empty (hold missed)
  "when hold mug" → no parse (ungrammatical)
  event: hold(object=cup), query: hold(object=mug) → no match

After:
  "A boy has a mug in his hand." → hold(person, cup) via implied rule
  "when hold mug" → hold(object=cup) via keyword fallback + normalization
  event: hold(object=cup), query: hold(object=cup) → match
```

### Demo Caption Before vs After

Caption:
```
"The image shows a young boy sitting at a wooden table with a cup of coffee in his hand."
```

| Stage | Before | After |
|-------|--------|-------|
| Explicit extraction | `show`, `sit` (maybe) | `show`, `sit` |
| Implied extraction | — | `hold(person, cup)` |
| Objects normalized | — | `coffee cup` → `cup` |
| Query `when hold cup` | parse fails | `hold(object=cup)` |
| Symbolic match | miss | **match at 28.6s** |

### Object Alias Examples

| Caption word | Normalized |
|-------------|-----------|
| `mug` | `cup` |
| `coffee cup` | `cup` |
| `cups` | `cup` |
| `remote control` | `remote` |
| `vacuum cleaner` | `vacuum` |
| `cell phone`, `cellphone` | `phone` |
| `backpack`, `purse` | `bag` |
| `refrigerator` | `fridge` |
| `sofa`, `leather couch` | `couch` |

### Implied Hold Rule

```
Detection: <object> ... in ... hand
Action:    hold(subject=person, object=<normalized object>)

Examples:
  "cup of coffee in his hand"  → hold(person, cup)  ✓
  "mug in her hand"            → hold(person, cup)  ✓

Rejected:
  "cup on the table"               → no hand → skip
  "cup near his hand"              → no "in" → skip
  "points at cup with his hand"    → no "in" → skip
```

### Keyword Fallback Examples

| Query | Before | After |
|-------|--------|-------|
| `when hold cup` | parse fails | `hold(object=cup)` |
| `open door` | `open(args={})` | `open(object=door)` |
| `hold mug` | `hold(object=mug)` | `hold(object=cup)` |
| `sit couch` | `sit(object=couch)` | `sit(args={})` |
| `walk door` | `walk(object=door)` | `walk(args={})` |
| `close fridge` | `close(object=fridge)` | `close(object=fridge)` |

### Before vs After Summary

| Area | Before | After |
|------|--------|-------|
| Object vocabulary | Raw tokens (`mug`, `remote control`) | Normalized (`cup`, `remote`) via aliases |
| Multi-word objects | Single token (`control`) | Full phrase via `_extended_dobj_text` |
| Implied actions | None | `in ... hand` → `hold(person, object)` |
| Short query parsing | Dependency parse only | Keyword fallback for ≤4 word queries |
| Predicate dedup | None | `_dedupe_predicates()` removes duplicates |
| Demo caption + query | No match | Match at correct timestamp |

### Main Benefit

The upgrade makes symbolic matching work on natural captions and natural queries simultaneously:

- Captions no longer need to use exact canonical object names — normalization maps synonyms.
- Captions no longer need explicit action verbs — implied rules detect possession patterns.
- Queries no longer need full grammatical sentences — keyword fallback handles short forms.
- Object normalization is consistent across extraction and query parsing, so event and query objects align.

### Presentation Slide Takeaway

**Before:** Symbolic logic extraction was brittle — synonyms broke object matching, implied actions were invisible, short queries failed.

**After:** v2 extraction adds:
1. Object normalization (mug→cup, remote control→remote)
2. Implied action rules (cup in hand→hold)
3. Keyword query fallback (when hold cup→hold(object=cup))

```
Before: caption + query → different object names → miss
After:  caption + query → normalized + implied + keyword → match
```

## Vision Fallback with OpenRouter Qwen3-VL (2026-06-07)

### Problem

Temporal RAG improves evidence quality but still relies entirely on text captions. If BLIP/Florence-2 captions miss an action, object, or relation, the LLM cannot recover — it has no pixels to verify against. Low-confidence LLM answers slip through or are discarded unnecessarily.

### Solution: Temporal RAG → Vision Verification

Use the OpenRouter VLM `qwen/qwen3-vl-32b-instruct` as a visual fallback when Temporal RAG is not confident enough. The text-first pipeline selects candidate time windows; the VLM checks actual video frames to confirm or correct.

### Architecture

```
Temporal RAG (text-only)
    ↓
  confident? → return answer
    ↓ no / low confidence
  take top EvidencePacket
    ↓
  select 3-5 representative frames from packet window
    ↓
  lazy-cache frames → artifacts/frames/<video_id>/<timestamp_ms>.jpg
    ↓
  send frames + packet evidence → Qwen3-VL via OpenRouter
    ↓
  VLM confident? → return answer (route="vision_fallback")
    ↓ no
  raw caption RAG fallback
```

### Components

| Module | File | Responsibility |
|--------|------|----------------|
| Frame selection + cache | `src/temolog/vision_frames.py` | Select representative timestamps from EvidencePacket, lazy-extract JPEGs via OpenCV |
| Vision API caller | `src/temolog/vision_fallback.py` | Call Qwen3-VL via OpenRouter, parse structured confidence/answer |
| Routing integration | `scripts/run_query.py` | Wire vision fallback into `run_auto_route()` after Temporal RAG, before raw RAG |
| Packet exposure | `src/temolog/temporal_rag.py` | `retrieve_temporal_packets()` exposes ranked packets without triggering text LLM |

### Frame Selection Policy

For the top EvidencePacket, select up to 5 timestamps from:
- `packet.start_time`, anchor midpoint, `packet.end_time`
- Overlapping event midpoints (closest to anchor)
- Caption timestamps within packet range (closest to anchor)

Deduplicated (tolerance: 0.25s), capped at `max_frames`. Example:

```
Packet: 10.0-20.0s, anchor midpoint: 13.5s
Event: 13.0-15.0s, captions at 11.0s, 14.0s
→ frames: 10.0s, 11.0s, 13.5s, 14.0s, 20.0s
```

### Env Configuration

```bash
OPENROUTER_API_KEY=<your-openrouter-key>
OPENROUTER_MODEL=qwen/qwen3-vl-32b-instruct
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
OPENROUTER_HTTP_REFERER=optional
OPENROUTER_TITLE=TempoLog
```

Stored in `.env`, read at runtime via `os.environ.get()`. OpenAI-compatible API — uses existing `openai` dependency with `base_url` pointed at OpenRouter.

### CLI Usage

```bash
# Full pipeline with vision fallback
python scripts/run_query.py <video_id> "person hold bag"

# Disable vision fallback
python scripts/run_query.py <video_id> "person hold bag" --no-vision-fallback

# Custom confidence threshold
python scripts/run_query.py <video_id> "person hold bag" --vision-threshold 0.5

# Custom frame cache directory
python scripts/run_query.py <video_id> "person hold bag" --frame-cache-dir /path/to/cache
```

### Routing Flow

```
auto-route
  → symbolic match (if router permits)
  → Temporal RAG / structured
      → confident (confidence >= 0.45)? → return structured
      → not confident
          → video_path available? → select frames → Qwen3-VL
              → VLM confident? → return vision_fallback
              → VLM unsure → fall through
          → no video_path? → fall through
  → raw caption RAG (final fallback)
```

### Design Decisions

| Decision | Rationale |
|----------|-----------|
| Keep Temporal RAG as text-first retriever | Uses cheap text retrieval to narrow candidate windows before expensive VLM call |
| Only 3-5 frames per query | VLM latency/cost proportional to frame count; 3-5 frames sufficient for action verification |
| Lazy frame cache, not full video cache | 9000 frames/video wasteful; VLM needs 3-5/query. Cache only selected frames |
| Separate `_call_vlm` helper | Consistent with existing `_call_llm` pattern in `llm_answerer.py`; allows clean mocking in tests |
| OpenRouter via OpenAI-compatible client | No new dependencies; reuse existing `openai` package |
| Vision fallback before raw caption RAG | VLM provides visual ground truth when text evidence is thin; raw RAG is fallback of last resort |

### Tests

| File | Tests | Coverage |
|------|-------|----------|
| `tests/test_vision_frames.py` | 6 | Frame selection, dedup, cache path, cache hit, data URL |
| `tests/test_vision_fallback.py` | 9 | Prompt building, message construction, confidence/answer parsing, no-API-key, below-threshold, VLM-abstains, above-threshold, empty packets |
| `tests/test_temporal_rag.py` | 5 (+1 new) | `retrieve_temporal_packets` delegation via run_temporal_rag |
| `tests/test_run_query_temporal_rag.py` | 3 (+2 new) | Vision fallback fires before raw RAG, vision skipped when video_path=None |

### Before vs After

| Area | Before | After |
|------|--------|-------|
| Temporal RAG weak answer | Return no answer or heuristically-scored guess | Vision verification of candidate window |
| Grounding | Text captions only (no pixel access) | Text + visual frames from exact timestamps |
| Fallback order | Symbolic → Temporal RAG → raw caption RAG | Symbolic → Temporal RAG → Vision VLM → raw caption RAG |
| New route | — | `vision_fallback` |
| CLI control | Auto/symbolic/rag | + `--no-vision-fallback`, `--vision-threshold`, `--frame-cache-dir` |
| Frames cached | None | Only selected VLM frames (3-5 per query) |
