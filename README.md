# TempoLog

TempoLog is an NLP final project for temporal logic retrieval from video.

## Setup

1. Install dependencies with `pip install -e .`.
2. Download `en_core_web_sm` with `python -m spacy download en_core_web_sm`.
3. Place the Charades annotation files in `data/Charades/`.
4. Place the Charades 480p videos in `data/Charades_v1_480/`.

## Charades-first flow

1. Sample frames from a Charades video.
2. Generate BLIP captions from those frames.
3. Parse captions into raw predicates.
4. Normalize BLIP predicates and Charades labels into one canonical action vocabulary.
5. Merge normalized predicates into events and run symbolic matching.
6. Evaluate normalized events against Charades temporal spans.