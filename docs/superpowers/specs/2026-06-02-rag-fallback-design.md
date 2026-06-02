# TempoLog RAG Fallback Design

**Goal:** Keep TempoLog's current symbolic matcher for simple action questions, and add a small RAG/LLM fallback path for detailed scene-description questions.

## Summary

TempoLog currently works well for simple action-centric questions such as "when did he sit?" or "when did he stand?". It is weaker for richer scene-detail questions such as "when was he sitting in front of the computer?" because those details often exist in BLIP frame captions but are not preserved in the normalized symbolic event representation.

The new design keeps the existing symbolic pipeline as the default path and adds a second retrieval path for harder questions. A simple explicit router decides which path to use. The fallback path searches BLIP frame captions, retrieves the most relevant timestamps, and lets an LLM choose the best answer from only those retrieved captions.

## Architecture

TempoLog will have two parallel query paths:

1. **Symbolic path**
   - Used for short, simple action questions
   - Reuses the current pipeline:
     - BLIP captions
     - spaCy parsing
     - predicate extraction
     - normalization
     - event merging
     - symbolic matcher

2. **RAG/LLM fallback path**
   - Used for detailed descriptive questions
   - Uses:
     - BLIP frame captions as evidence
     - caption retrieval over frame-level caption records
     - LLM reasoning only over top retrieved caption candidates

The system should not replace BLIP, replace the symbolic matcher, or ask the LLM to understand the whole video directly.

## Routing Logic

The first version should use a very simple, explicit router instead of an agent.

### Route to symbolic path when:
- the query is short
- the query mostly uses known canonical actions such as:
  - `sit`
  - `stand`
  - `hold`
  - `walk`
  - `take`
  - `put`
  - `open`
  - `close`
- the query arguments are already modeled by the current symbolic system

Examples:
- "when did he sit?"
- "when did he stand?"
- "when did he hold the bag?"

### Route to RAG/LLM path when:
- the query contains richer scene-detail phrases
- the query uses spatial phrases such as:
  - `in front of`
  - `near`
  - `next to`
  - `beside`
- the query asks for details that are usually not preserved in `EventSpan.args`

Examples:
- "when was he sitting in front of the computer?"
- "when was he standing near the table?"
- "when was he holding the bag beside the chair?"

This router should be easy to read, easy to debug, and easy to extend later.

## RAG/LLM Fallback Path

The fallback path should work like this:

1. Accept the user question
2. Search BLIP frame captions
3. Retrieve the top matching captions with timestamps
4. Pass only those retrieved captions and the question to the LLM
5. Ask the LLM to choose:
   - the best timestamp
   - or the best short time window
   - or no confident answer

The LLM should never receive the entire video or the entire caption dataset. It should only see a small, retrieved evidence set.

### Example

Question:
- "when was he sitting in front of the computer?"

Retrieved candidates:
- `12.0s: a man sitting in a chair in front of a computer`
- `12.2s: a man sitting at a desk with a computer`
- `18.0s: a man sitting in a chair in a room`
- `29.8s: a man standing in a room with a bag`

The retriever finds possible evidence. The LLM then picks the best answer around `12s`.

## Retrieval Unit Choice

The first version should retrieve over **individual frame captions**, not merged event summaries.

### Why frame captions first:
- they already exist
- they preserve more visual detail
- they are simpler to use immediately
- detailed phrases like `in front of a computer` may disappear if frames are merged too early into short summaries

Later versions may add clip-level or event-level summaries as a second retrieval layer, but not in the first version.

## Outputs

Both query paths should return a shared output format so the rest of the system stays consistent.

The first version should return:
- best timestamp
- or short time window
- or `no confident answer`

A shared result shape should include:
- selected route (`symbolic` or `rag`)
- answer timestamp or window
- explanation text
- confidence
- supporting evidence

For the fallback path, supporting evidence should include the retrieved captions and their timestamps.

## New Components

The first version will likely need these new modules:

1. **Router module**
   - decides symbolic vs fallback path

2. **Caption retrieval module**
   - indexes or searches frame captions
   - returns top-k caption candidates with timestamps

3. **LLM answerer module**
   - receives question + retrieved captions only
   - chooses the best answer or abstains

4. **Shared query-result type**
   - keeps outputs consistent across both paths

## Boundaries

This design should **not** do the following in the first version:
- no full-video LLM analysis
- no agent deciding everything
- no replacement of BLIP
- no replacement of symbolic matching
- no large multi-step planning system
- no attempt to make the LLM the main system brain

The fallback exists only to cover the descriptive-detail gap that the symbolic path cannot reliably answer.

## Testing Strategy

### Router tests
- verify simple action questions go to symbolic path
- verify descriptive-detail questions go to fallback path

### Retrieval tests
- verify the correct caption appears in top-k for known detailed questions

### LLM-answer tests
- verify the LLM sees only retrieved captions, not the full dataset
- verify it selects the right timestamp or abstains when evidence is weak

### Integration tests
- symbolic path still answers existing action questions correctly
- detailed questions become answerable through fallback path

### Real-data checks
Use real Charades examples such as:
- "when was he sitting in front of the computer?"
- "when was he standing near the table?"
- "when was he holding the bag beside the chair?"

## Success Criteria

The first version is successful if:
- the symbolic pipeline still works unchanged for simple action questions
- the router is explicit and understandable
- detailed scene-description questions become answerable
- RAG searches frame captions directly
- the LLM only reasons over retrieved caption evidence
- the design remains small, explainable, and practical

## Decision Log

1. Keep Option 1:
   - symbolic default path plus RAG/LLM fallback

2. Use a simple explicit router:
   - no agent router in first version

3. Retrieve over frame captions first:
   - not event summaries

4. Use the LLM only as final chooser:
   - not as the main retrieval engine
   - not as whole-video interpreter

## Final Design Statement

TempoLog should remain a symbolic video-query system for simple action questions, while adding a narrow RAG/LLM fallback for detailed descriptive questions that are better answered from BLIP frame captions than from normalized symbolic events.
