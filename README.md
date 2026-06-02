# TempoLog

TempoLog is an NLP final project for temporal logic retrieval from video.

## Setup

1. Install dependencies.
2. Download `en_core_web_sm` with `python -m spacy download en_core_web_sm`.
3. Place the ActivityNet 1.2 annotation file in `data/activitynet/annotations/`.
4. Add a curated subset of validation videos to `data/activitynet/videos/`.

## Demo flow

1. Sample frames from a video.
2. Generate and cache BLIP captions.
3. Convert captions to predicates and merged events.
4. Run a natural-language query through the matcher.
5. Compare TempoLog against the Sentence-BERT baseline.

## Evaluation

Use a small curated query set over ActivityNet 100 validation videos and report `Precision@1`, `MRR`, and qualitative error analysis.
