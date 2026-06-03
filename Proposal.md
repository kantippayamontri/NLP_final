Here is a **detailed project proposal** for **TempoLog: Temporal Logic Retrieval from Video**. It incorporates **dependency‑to‑logic translation**, **temporal knowledge graph reasoning**, and a **hybrid symbolic + RAG/LLM query pipeline**.

---

# Project Proposal: TempoLog

## Temporal Logic Retrieval from Video Using NLP + Hybrid Reasoning

**Team:** [Your Names]  
**Course:** Natural Language Processing (Spring 2026)  
**Date:** June 2, 2026  

---

## 1. Executive Summary

**Problem:**  
Current video search tools (e.g., YouTube, surveillance systems) cannot answer **multi‑step, temporally ordered queries** such as: *“Find scenes where a person hands an object to another, then the first person leaves the room.”* Existing solutions rely on keyword matching or single‑event caption retrieval, which fail at understanding **event sequences** and **entity persistence**.

**Solution:**  
TempoLog treats video as a **temporal text document**. Using **NLP techniques** (no custom vision training), we:
- Convert video frames to text captions using a **dual‑model strategy**:
  - **BLIP** (`Salesforce/blip-image-captioning-base`) for concise captions that feed the symbolic reasoning path.
  - **Florence‑2** (`florence-community/Florence-2-base`) for rich, detailed captions that power the RAG + LLM fallback path.
- Parse each caption into a **dependency tree** (spaCy).
- **Normalize** parsed actions into a shared canonical predicate vocabulary (e.g., `jogging` → `walk`).
- Convert dependency trees into **logical predicates** (e.g., `give(man, woman, bag)`).
- Build a **temporal knowledge graph** with time‑indexed events.
- Answer natural language queries via **symbolic pattern matching** for action questions, and a **RAG + LLM fallback** for detailed scene‑description questions.

**Innovation:**  
This is the first system that combines **symbolic temporal reasoning** over video events with a **semantic normalization layer** and a **hybrid query router** that intelligently chooses between fast symbolic matching and deep retrieval‑augmented generation. It directly applies dependency parsing, knowledge graphs, sentence embeddings, and inference in semantic space – all core NLP topics from our course.

**Impact:**  
Use cases include security footage analysis, surgical training review, sports event retrieval, and assistive technology for the visually impaired.

---

## 2. Problem Statement & Motivation

### 2.1 Real‑World Need
- Security cameras generate petabytes of video; manually searching for “person hands over object then leaves” is impossible.
- Educational videos (e.g., chemistry labs) require finding sequential steps like “pour liquid then heat the mixture.”
- Current video retrieval systems are either:
  - **Keyword‑based** (misses meaning)
  - **Clip‑level similarity** (no temporal ordering)
  - **End‑to‑end vision models** (require massive labeled data, not explainable)

### 2.2 Limitations of Existing NLP‑Only Approaches
- Pure caption retrieval (embedding + cosine) treats each frame independently and cannot enforce **same entity** across time or **order constraints**.
- Standard RAG over captions returns isolated clips, not event sequences.
- Pure symbolic systems struggle with **synonymy** (e.g., “jogging” vs. “walking”) and **scene detail** (e.g., “in front of a computer”).

### 2.3 Why Our Approach is Novel
We **bridge NLP and temporal reasoning** by:
- Using dependency parsing to extract **logical structure** from text.
- Adding a **normalization layer** that maps BLIP‑generated action synonyms into a canonical predicate space.
- Storing events as **time‑stamped predicates** (a temporal knowledge graph).
- Answering queries via **symbolic pattern matching** for action queries, and **RAG + LLM** for detailed scene queries.
- Using **Charades** annotations as ground truth for evaluation.

---

## 3. Technical Approach

### 3.1 Overview Diagram

```
Video (.mp4)
    │
    ▼ [Frame sampling: 5 fps]
Frames
    │
    ├──── ▼ [BLIP image captioning] ────► Short captions (symbolic path)
    │
    └──── ▼ [Florence‑2 captioning] ────► Rich captions (RAG path)
         │
         ▼ [spaCy dependency parsing]
    Dependency trees
         │
         ▼ [Rule‑based logic converter]
    Raw predicates: jogging(agent), holding(agent, object)
         │
         ▼ [Normalization layer]
    Canonical predicates: walk(subject), hold(subject, object)
         │
         ▼ [Temporal knowledge graph store]
    List of events with start/end frame indices
         │
         ▼ [Query processor]
    NL query → dependency parse → temporal logic pattern
         │
         ▼ [Hybrid router]
    Action query? ──► Symbolic matcher (fast, explainable)
    Detail query? ──► RAG + LLM (deep, flexible)
         │
         ▼ [Output]
    Video clip(s) with explanation
```

### 3.2 Detailed Steps

#### Step 1: Frame Sampling & Captioning
- **Sampling rate:** 5 frames per second (configurable via `--fps`).
- **Dual‑model strategy:**
  - **Symbolic path:** BLIP (`Salesforce/blip-image-captioning-base`, ~224M params). Produces short, simple captions (5‑10 words) ideal for dependency parsing and predicate extraction.
  - **RAG path:** Florence‑2 (`florence-community/Florence-2-base`, ~231M params). Uses `<MORE_DETAILED_CAPTION>` task prompt. Produces rich, multi‑sentence descriptions (50‑100 words) that improve SBERT retrieval relevance and LLM answer quality.
- **Caching:** Captions are cached to JSON after first run to avoid re‑generation. Cache key includes model name (`{video_id}_{model}.json`).
- **Output per frame:** A short sentence (BLIP) or detailed paragraph (Florence‑2).

#### Step 2: Dependency Parsing
- **Tool:** spaCy (`en_core_web_sm`).
- **Output:** A dependency tree with labeled relations (nsubj, dobj, prep, pobj, acl, xcomp, etc.).
- **Example:**  
  *“The man hands a bag to a woman.”*  
  → `nsubj(hands, man)`, `dobj(hands, bag)`, `prep(hands, to)`, `pobj(to, woman)`
- **Fallback for participles:** Captions like *“a man sitting in a chair”* have `sitting` with dep=`acl` and no `nsubj` child. We use the head noun (`man`) as the subject fallback.

#### Step 3: Dependency → Logical Predicate Conversion
We define a **small set of rule templates** that map dependency patterns to logical forms. These rules cover common action verbs (hand, give, take, leave, walk, enter, hold, open, close, sit, stand, put, etc.):

| Dependency pattern | Logical predicate |
|--------------------|-------------------|
| `nsubj(verb, A)` + `dobj(verb, O)` + `prep(verb, to)` + `pobj(to, B)` | `give(A, B, O)` |
| `nsubj(verb, A)` + `dobj(verb, O)` | `take(A, O)` |
| `nsubj(verb, A)` + `prep(verb, into)` + `pobj(into, L)` | `enter(A, L)` |
| `nsubj(verb, A)` + `prep(verb, from)` + `pobj(from, L)` | `leave(A, L)` |
| `nsubj(verb, A)` + `dobj(verb, O)` | `hold(A, O)` |
| `nsubj(verb, A)` + `prep(verb, in/on)` + `pobj(in, L)` | `sit(A, L)` / `stand(A, L)` |

**Implementation:**  
We write a Python function `dep_to_logic(doc, frame_time)` that traverses the dependency tree and outputs a list of `PredicateRecord` dataclass instances. Each predicate stores:

```python
@dataclass
class PredicateRecord:
    predicate: str          # canonical normalized verb (e.g., "walk")
    raw_predicate: str | None   # original BLIP verb (e.g., "jogging")
    args: dict[str, str]    # {"subject": "man", "object": "bag"}
    time_sec: float
    frame_index: int
    normalization_source: str | None   # "manual", "embedding", or "unmapped"
```

#### Step 4: Normalization Layer (New)
BLIP captions are noisy and use synonyms (e.g., `jogging`, `grabbing`, `sprinting`). We add a **normalization module** that maps raw parsed verbs into a **canonical predicate vocabulary**:

- **Manual aliases:** High‑confidence mappings (e.g., `jog` → `walk`, `grasp` → `hold`, `grab` → `hold`).
- **Embedding fallback:** For unrecognized verbs, we encode the verb and canonical predicates with Sentence‑BERT (`all-MiniLM-L6-v2`) and pick the nearest neighbor if cosine similarity exceeds a threshold (0.55).
- **Charades label mapping:** We map Charades human‑readable labels (e.g., `Holding a bag`) into the same canonical space for evaluation alignment.

**Canonical predicate inventory (first pass):** `walk`, `hold`, `take`, `put`, `open`, `close`, `sit`, `stand`, `give`, `leave`, `enter`.

For multi‑frame actions, we merge consecutive frames with the same canonical predicate (e.g., 10 frames of “sitting” → one `sit` event with duration).

#### Step 5: Temporal Knowledge Graph Construction
We store all normalized predicates in a **time‑indexed list**. Each `EventSpan` has:
- `type` (canonical predicate)
- `args` (subject, object, location, recipient)
- `start_time`, `end_time`
- `frame_start`, `frame_end`

**Merging logic:** Adjacent frames with the same canonical predicate and args are merged. The adjacency threshold is **time‑based** (≤ 2.0 seconds apart) rather than strict frame‑index adjacency, making it robust across different FPS settings.

#### Step 6: Query Processing (Natural Language → Temporal Pattern)
- **Parse query** with the same spaCy pipeline.
- **Convert query dependency tree** to a temporal logic pattern using the same rule templates.
- **Normalize query verbs** through the same normalization layer (e.g., user asks “when did he jog?” → normalized to `walk`).
- **Handle temporal connectives:** “and then”, “followed by”, “after” → sequence operator `THEN`.  
  Example: `give(A, B, O) THEN leave(A)` means find a `give` event and a later `leave` event with the same subject `A`.
- **Generic pronoun support:** Queries using `he`, `she`, `they`, `someone`, `a person`, `the man`, etc. are treated as wildcards that match any subject.

**Query example:**  
*“Find scenes where a person hands an object to another person, and then the first person leaves the room.”*  
→ Pattern: `give(subject=X, recipient=Y, object=Z) THEN leave(subject=X)`

#### Step 7: Hybrid Router & Pattern Matching
We implement a **hybrid query router** that decides which path to use:

**Symbolic Matcher (fast, explainable):**
1. Finds all events matching the first predicate.
2. For each candidate, searches forward in time for a matching second predicate with **same subject**.
3. Returns the temporal segment from the start of the first event to the end of the second event.
4. Ranks multiple matches by temporal closeness.

**RAG + LLM Fallback (deep, flexible):**
1. Triggered for detailed scene questions (e.g., “when is the man in front of the computer?”).
2. Uses **Florence‑2 captions** — their rich detail improves SBERT retrieval relevance.
3. Retrieves top‑k frame captions using Sentence‑BERT cosine similarity.
4. Passes retrieved captions + query to an LLM (OpenAI GPT‑4o‑mini) for final answer extraction.
5. Returns timestamped answer with supporting evidence.

Both paths return a unified `QueryResult` with: `route`, `answer`, `explanation`, `confidence`, `evidence`.

#### Step 8: Output Generation
- Extract the video sub‑clip using `moviepy`.
- Provide an **explanation** in natural language.
- Show confidence score and matched route.

### 3.3 Baseline for Comparison
We implement a **simple caption‑embedding baseline**:
- Encode each caption with Sentence‑BERT (`all-MiniLM-L6-v2`).
- Encode query with same model.
- Cosine similarity to retrieve the single best‑matching frame (ignoring temporal order and entity tracking).

We will compare TempoLog against this baseline on complex multi‑step queries.

---

## 4. Data & Evaluation

### 4.1 Datasets
We use **Charades** (9,848 videos, 157 action classes, temporal annotations) as our primary dataset. Charades provides:
- Dense temporal action annotations with start/end times.
- Human‑readable action labels (e.g., `Holding a bag`, `Walking through a doorway`).
- Natural language descriptions in `script` and `descriptions` columns.

We map Charades labels into our canonical predicate space for evaluation alignment.

### 4.2 Evaluation Queries (Example Set)
We define queries of varying difficulty:

| Query Type | Example |
|------------|---------|
| Simple event | “Find a person holding a bag.” |
| Transfer + subject persistence | “Person hands object to another, then first person leaves.” |
| Location change | “Person enters a room then exits.” |
| Synonym normalization | “When did the man jog?” (expects walk event) |
| Generic pronoun | “When did he sit?” (matches any subject) |
| Scene detail | “When is the man in front of the computer?” (RAG path) |

### 4.3 Metrics
- **Precision@1** (is the top‑returned clip correct?)
- **Mean Reciprocal Rank (MRR)** across all queries.
- **Temporal Intersection over Union (IoU)** between returned clip and ground‑truth action interval.
- **Normalized predicate agreement** (how often does BLIP‑derived canonical predicate match Charades ground truth?).
- **Comparison with baseline** (embedding‑only) using the same queries.

### 4.4 Ground Truth
Charades annotations provide temporal action boundaries. We evaluate by:
1. Mapping Charades labels to canonical predicates.
2. Comparing BLIP‑derived normalized events against Charades spans.
3. Reporting per‑predicate accuracy and temporal overlap.

---

## 5. Syllabus Concepts Used

| Lecture Date | Concept | Where in TempoLog |
|--------------|---------|--------------------|
| March 13 | Dependency parse trees | Step 2 (spaCy parsing of captions & queries) |
| March 13 | Word embeddings / dense vectors | Baseline; normalization layer; RAG retrieval |
| March 13 | Cosine similarity / Vector space models | Baseline retrieval; embedding fallback normalization |
| March 13 | RAG vs context | RAG + LLM fallback for detailed scene queries |
| March 20 | Knowledge graphs | Temporal knowledge graph of events |
| March 20 | Inference in semantic space | Logical pattern matching across events |
| March 20 | Word2Vec (context) | Dependency parsing provides structural context |
| March 27 | Evaluation metrics (Precision, Recall, F1) | Precision@1, MRR, IoU |
| April 17 | Chain of Thought / Tree of Thought | Temporal reasoning analogous to CoT over events |
| April 17 | Agent systems (optional) | Hybrid router acts as a simple decision agent |
| May 29 | Structural parsing with BIO | Temporal BIO for action boundaries (simplified) |
| May 29 | Multimodal Transformers | BLIP + Florence‑2 are multimodal models (off‑the‑shelf) |
| May 29 | Model compression (optional) | Not required; focus on reasoning |

**Key differentiator:** We explicitly implement **symbolic inference over temporal knowledge graphs** with a **semantic normalization layer** and a **hybrid query router** – combining pure NLP reasoning with modern retrieval‑augmented generation.

---

## 6. Implementation Plan & Timeline

**Team size:** 3 members  
**Total duration:** 4 weeks (final project period)

| Week | Tasks |
|------|-------|
| **Week 1** | Set up frame sampling + BLIP + Florence‑2 captioning pipeline. Run on Charades videos. Cache captions. Build Charades CSV adapter. |
| **Week 2** | Implement dependency parsing (spaCy) and rule‑based logic converter. Add normalization layer (manual aliases + embedding fallback). Build temporal event list with time‑based merging. |
| **Week 3** | Implement query parser, hybrid router, and pattern matcher. Add generic pronoun support. Integrate RAG + LLM fallback. Build CLI demo. |
| **Week 4** | Create baseline (embedding retrieval). Run evaluation on Charades queries. Compare symbolic vs. RAG paths. Prepare presentation and demo video. |

**Risk mitigation:**  
- BLIP captioning may be slow → cache captions after first run.  
- Florence‑2 captioning is slower than BLIP (rich output + beam search default) → reduced to greedy decoding + token limit for speed; used only when `--model florence2` is specified.  
- Dependency parsing errors on long sentences → BLIP captions are usually short; we handle acl/xcomp participles with head‑noun fallback.  
- Synonym variability → normalization layer with manual aliases + embedding fallback.  
- Complex queries may require more rules → start with 10 canonical predicates, expand as needed.  
- LLM API costs → use lightweight GPT‑4o‑mini; cache responses.

---

## 7. Demo & Deliverables

1. **Live demo (or recorded video)** showing:
   - Input video (e.g., 30‑second scene from Charades).
   - Typing a complex query: *“Person hands an object to another, then first person leaves.”*
   - System returns the exact clip with overlaid explanation.
   - Side‑by‑side comparison with baseline.
   - Detailed scene query: *“When is the man in front of the computer?”* → RAG path returns timestamp.

2. **GitHub repository** with:
   - Code (Python package under `src/temolog/`).
   - README explaining setup and how to run.
   - Sample queries and evaluation results.

3. **Final report** (6‑8 pages) describing:
   - Problem, approach, experiments, results, and limitations.
   - Explicit mapping to course concepts.
   - Error analysis: parsing failures, normalization misses, RAG vs. symbolic path comparison.

4. **Presentation slides** (10‑12 slides) for in‑class pitch.

---

## 8. Why This Project Deserves a High Score

- **Originality:** First system combining symbolic temporal reasoning with semantic normalization and a hybrid RAG/LLM fallback for video retrieval.
- **Technical depth:** Implements dependency parsing → logic translation → normalization → temporal knowledge graph → hybrid pattern matching. Not just an API call.
- **Course alignment:** Uses 10+ concepts from the syllabus in a non‑trivial, integrated way.
- **Real‑world relevance:** Directly addresses a gap in video search for security, education, and robotics.
- **Rigor:** Includes baseline comparison, quantitative evaluation on Charades, per‑predicate accuracy, and error analysis.
- **CEO‑level thinking:** Clear value proposition, addresses market need, and presents a demo that stakeholders immediately understand.

---

## 9. Future Work (if time permits)

- Add **multi‑agent verification** (one agent extracts events, another checks consistency).
- Support **negation** (“does not hand”).
- Incorporate **BIO temporal segmentation** for more precise action boundaries.
- Expand canonical predicate inventory automatically from dataset statistics.
- Deploy as a web app using Streamlit.

---

## 10. Conclusion

TempoLog transforms video into a **temporal knowledge graph** using NLP techniques, then goes beyond pure symbolic reasoning by adding a **semantic normalization layer** and a **hybrid query router** that intelligently chooses between fast symbolic matching and deep RAG/LLM retrieval. This project is challenging, innovative, and fully aligned with the advanced topics of this course. We are confident it will earn top marks.

---

**Appendix (Example Outputs)**

> **Symbolic query:** “Find scenes where a person hands an object to another, then the first person leaves.”  
> **System output:**  
> *“Matched event sequence: give(man, woman, bag) at 3.2‑6.1s → leave(man, room) at 12.0‑14.5s. Returning clip 3.2‑14.5s (11.3 seconds). Confidence: 0.96. Route: symbolic.”*

> **RAG query:** “When is the man in front of the computer?”  
> **System output:**  
> *“At 5.2‑7.8s the man is sitting in a chair in front of a computer. Supporting captions: [5.2s] ‘a man sitting in a chair in front of a computer’, [6.0s] ‘a man sitting in a chair looking at a computer’. Route: rag.”*

---

This proposal is ready for your professor. Good luck!
