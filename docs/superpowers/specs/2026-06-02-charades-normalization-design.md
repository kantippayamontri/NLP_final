# Charades Normalization Design

## Goal

Adapt TempoLog to use Charades as the primary dataset without replacing the existing BLIP-driven captioning pipeline. BLIP remains the only caption source. Charades provides ground-truth temporal action spans and label vocabulary that will be used for normalization, evaluation, and optional query synonym support.

## Scope

This design replaces the current ActivityNet-first workflow with a Charades-first workflow for development and evaluation.

In scope:
- Use Charades videos from `data/Charades_v1_480/`
- Use Charades annotations from `data/Charades/`
- Keep BLIP captioning as the only inference-time caption source
- Keep spaCy parsing, symbolic predicate extraction, event merging, and query matching
- Add a normalization layer that maps BLIP-derived actions and Charades labels into one shared canonical predicate space
- Add evaluation against Charades temporal action spans

Out of scope:
- Replacing BLIP captions with Charades text
- Parsing Charades labels instead of BLIP captions at runtime
- Removing the symbolic matcher in favor of embedding-only retrieval
- Broadening the predicate inventory beyond a narrow first-pass set unless tests show clear need

## Current Constraint

The current TempoLog system is built around `video -> BLIP captions -> spaCy parse -> rule-based predicates -> merged events -> query matching`. Charades does not fit as a drop-in replacement for ActivityNet because it provides annotated action spans instead of free-form captions. The system therefore needs a bridge that preserves the BLIP-based inference path while making Charades useful for supervision and evaluation.

## Architecture

The runtime pipeline remains:

1. Sample frames from a Charades video
2. Generate captions with BLIP
3. Parse caption text with spaCy
4. Extract raw predicates with the existing rule-based logic layer
5. Normalize raw predicates into a canonical action inventory
6. Merge adjacent predicates into events
7. Match natural-language queries against normalized events

Charades participates in a parallel data path:

1. Read Charades CSV annotations
2. Expand each `actions` field into temporal spans
3. Map each Charades action label into the same canonical action inventory
4. Compare normalized BLIP-derived events against normalized Charades spans for evaluation

This preserves the original research story: inference still depends on BLIP captions and symbolic parsing, while Charades supplies a reliable evaluation target and vocabulary anchor.

## Core Design Decision

BLIP remains the only caption source. Charades labels do not replace, augment, or rewrite BLIP caption text before parsing.

Instead, normalization happens after predicate extraction:

- BLIP text is parsed into a raw predicate such as `jog`
- Charades labels are converted into a raw label such as `jogging`
- Both are normalized into the same canonical predicate such as `walk`

This keeps the model honest at inference time while still allowing semantic equivalence across different phrasings.

## Canonical Predicate Inventory

The first pass should stay narrow and only include actions that are both common in Charades and reasonably extractable from BLIP captions.

Recommended initial canonical predicates:
- `walk`
- `hold`
- `take`
- `put`
- `open`
- `close`
- `sit`
- `stand`

Optional second-pass predicates, only if needed after the first evaluation pass:
- `run`
- `drink`
- `eat`
- `watch`

Each canonical predicate should define the expected argument shape. For the first pass, object-centric actions are preferred because Charades labels often include concrete household objects.

Examples:
- `hold(subject, object)`
- `take(subject, object)`
- `open(subject, object)`
- `walk(subject)`

The subject can be standardized to `person` for Charades evaluation, since the dataset is centered on household actions and does not provide rich entity identity.

## Normalization Strategy

Normalization has three layers.

### 1. Manual alias mapping

Use a small explicit mapping table for high-confidence cases.

Examples:
- `jog`, `jogging`, `walking` -> `walk`
- `grasp`, `grabbing`, `holding` -> `hold`
- `picking up`, `taking` -> `take`
- `placing`, `putting down` -> `put`

This should be the preferred path because it is easy to explain and debug.

### 2. Charades label mapping

Map supported Charades class labels into canonical predicates plus optional object arguments.

Examples:
- `Holding a bag` -> `hold(object="bag")`
- `Taking a bag from somewhere` -> `take(object="bag")`
- `Walking through a doorway` -> `walk()`
- `Opening a refrigerator` -> `open(object="refrigerator")`

Only clean, high-confidence labels should be mapped in the first pass. Unsupported labels should remain unmapped.

### 3. Embedding fallback

If a BLIP-derived verb or Charades label is not covered by the manual mapping table, use text embeddings as a fallback to choose the nearest canonical predicate.

Recommended behavior:
- Embed the raw action text
- Embed the canonical predicate labels or short descriptions
- Select the nearest candidate only if similarity exceeds a conservative threshold
- Record that the mapping source was `embedding`

If no candidate clears the threshold, the action should remain unmapped.

This keeps embeddings in a support role rather than replacing symbolic reasoning.

## Data Model Changes

The system should preserve both raw and normalized action information so debugging and reporting stay transparent.

Recommended additions:
- raw predicate text from BLIP parsing
- normalized predicate label
- normalization source: `manual`, `embedding`, or `unmapped`
- optional normalized object argument if available

Charades-derived records should preserve:
- `video_id`
- `start_time`
- `end_time`
- original class code
- original human-readable class label
- normalized predicate label
- normalized arguments

The existing internal event representation can stay close to the current `EventSpan`, but evaluation may need a lightweight Charades annotation record separate from BLIP-derived events.

## Query Behavior

Queries should target the canonical predicate inventory, not raw BLIP verbs.

That means the query system should support synonym normalization as well.

Examples:
- user query `person jogging` -> normalized to `walk`
- user query `person grasping a bag` -> normalized to `hold(object="bag")`

The symbolic matcher should still operate over normalized internal events. No changes are needed to the matching model beyond making sure it uses normalized predicates and normalized arguments.

## Evaluation Plan

Charades becomes the primary evaluation dataset.

Evaluation should measure:
- how often BLIP-derived normalized predicates align with normalized Charades spans
- whether TempoLog retrieves the correct video or window for a query grounded in Charades actions
- where failures come from: captioning, parsing, normalization, or matching

Useful first-pass evaluation outputs:
- exact or near-exact predicate agreement after normalization
- temporal overlap between predicted event windows and Charades annotation spans
- per-predicate accuracy for the initial canonical inventory
- qualitative error cases showing raw BLIP text, parsed predicate, normalized predicate, and Charades target label

## Module Boundaries

The implementation should stay modular.

Recommended responsibilities:
- `captioning.py`: BLIP caption generation and caption cache only
- `logic.py`: raw predicate extraction from parsed BLIP text
- new normalization module: manual aliases, embedding fallback, normalization metadata
- new Charades adapter module: CSV loading, action expansion, Charades label mapping
- existing matcher/query modules: operate on normalized predicates
- new evaluation module or helpers: compare normalized BLIP-derived events against normalized Charades annotations

This keeps dataset-specific logic out of the captioning and parsing modules.

## Risks And Mitigations

### Risk: BLIP captions are too vague

Mitigation:
- keep the canonical predicate inventory narrow
- rely on normalization rather than broad raw verb coverage
- use qualitative error analysis to identify missing predicate families

### Risk: embedding fallback makes incorrect mappings

Mitigation:
- use manual mappings first
- require a conservative similarity threshold
- preserve mapping source metadata for auditability
- allow unmapped outcomes instead of forcing a label

### Risk: Charades labels are more specific than the canonical inventory

Mitigation:
- intentionally collapse fine-grained labels into broader canonical predicates
- evaluate at the canonical predicate level in the first pass

## First-Pass Success Criteria

The Charades migration is successful when:

- BLIP remains the only caption source in the inference path
- raw parsed actions can be normalized into a shared canonical inventory
- Charades labels can be normalized into that same inventory
- the symbolic matcher runs on normalized predicates without changing its core logic
- evaluation on Charades can report agreement and retrieval behavior using normalized predicates

## Decision Log

1. Keep BLIP as the only caption source.
2. Do not replace or augment caption text with Charades labels before parsing.
3. Use Charades as the primary dataset for supervision and evaluation.
4. Normalize both BLIP-derived actions and Charades labels into the same canonical predicate space.
5. Use embeddings only as a fallback when manual mappings are missing.
6. Keep the canonical predicate inventory intentionally small for the first pass.
