# TempoLog Presentation Script

## Title

**TempoLog: An NLP-Guided Video Action Timeline**

## Opening Hook

Imagine you receive a 30-second video and your task is simple: find where the important actions happen.

But in practice, you still have to scrub through the video manually. You pause, replay, guess, and search by eye.

My project asks one question:

**Can we turn a raw video into an explainable action timeline, so a user can understand and navigate the video faster?**

## Problem

Most video tools show video as pixels and timestamps.

But humans think in actions:

- Someone enters.
- Someone picks something up.
- Someone washes.
- Someone holds an object.

So instead of only showing a video player, I wanted to build a system that understands the video through language and turns it into a guide for editing or inspection.

## Main Idea

My project is called **TempoLog**.

TempoLog converts a video into an action timeline using NLP.

The key idea is:

**Video frames become captions. Captions become parsing structures. Parsing structures become actions. Actions become temporal blocks. Then the system rechecks uncertain actions using a Vision Language Model.**

## Workflow

The workflow has six steps.

First, the video is sampled into frames.

Second, each frame is captioned using a captioning model.

Third, the captions are processed using dependency parsing and semantic role labeling.

Fourth, the system extracts predicates like `person hold object`, `person wash dish`, or `person enter room`.

Fifth, similar predicates are merged over time into action spans.

Finally, uncertain actions are verified using a VLM, so the timeline is not only text-based but also visually grounded.

## Demo Setup

In the demo, the user does not start with a search box.

The user starts with the timeline.

Each row is a clean action type, such as `hold`, `wash`, `take`, or `stand`.

Each block shows when that action happens in the video.

This makes the interface feel closer to a video editing tool, because the user can click directly on an action instead of guessing the timestamp.

## Demo Script

Here is the video loaded in the interface.

At the bottom, we have the compact action timeline.

If I click an action block, the video jumps to that moment.

On the right side, the inspector shows metadata about this action:

- The action type.
- The time range.
- The parser confidence.
- The VLM recheck status.

Now I press **Explain this action**.

At this point, TempoLog collects local evidence around this action. It uses nearby captions, parser events, and sampled video frames. Then the VLM explains what is visually happening.

So instead of only saying `hold`, the system can say something more useful, like:

> The person appears to be holding an item near the counter, based on the sampled frames and local evidence.

## Why NLP Matters

The NLP part is important because the system is not just asking a vision model to describe the whole video.

It first structures the video through language.

The parser gives us action candidates.

Temporal merging gives us action spans.

Retrieval gives us local evidence.

The VLM is used only to verify and explain selected moments.

So the system is a hybrid:

- NLP gives structure.
- Temporal logic gives time.
- RAG gives evidence.
- VLM gives visual grounding.

## Technical Contribution

My main technical contribution is not just generating captions.

The contribution is building an action-centered pipeline:

Caption RAG alone can hallucinate because it retrieves a few isolated captions.

TempoLog improves this by aggregating actions over time and showing the evidence behind each action.

I also added a recheck system because some actions from captions and parsing can be noisy. For example, actions like `draw`, `give`, or `clean` may appear because of caption hallucination. The system marks these as uncertain and can verify them visually.

## Important Limitation

This is still a prototype.

It is not a perfect activity recognition system.

The result depends on caption quality, parser quality, and VLM accuracy.

But for a final project, this limitation is actually useful because it shows the real challenge:

**Video understanding is not only about generating one answer. It needs evidence, uncertainty, and user inspection.**

## Closing

To summarize:

TempoLog turns raw video into an explainable action timeline.

It helps users navigate video by action, not just by timestamp.

It combines NLP parsing, temporal aggregation, retrieval, and VLM verification.

The final goal is a lightweight video-editing assistant where users can quickly find, inspect, and understand important actions in a video.

Instead of asking the user to search through the video, TempoLog lets the video explain its own timeline.

## Final One-Liner

**TempoLog is not trying to replace a video editor. It is trying to give the editor a language-aware action map.**
