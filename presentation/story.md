# TempoLog Presentation Story

## One-Line Pitch

TempoLog turns a raw video into an NLP-guided action timeline, helping users find, inspect, and edit moments by semantic actions instead of manually scrubbing frame by frame.

## Problem

Video editing and video review are still timeline-heavy and manual. A user must watch or scrub through footage to find simple actions like:

- person washing dishes
- person holding a cup
- person sitting down
- person writing
- person opening something

This is slow because normal video timelines only show pixels and timestamps. They do not explain what actions happen at each moment.

## Core Idea

TempoLog treats video as a temporal language document.

The system samples frames, generates captions, parses captions with dependency parsing or SRL, normalizes actions into logical predicates, merges repeated predicates into temporal event spans, and displays those spans as an action timeline.

Instead of asking "where in the video is this?", users can inspect the timeline directly or ask natural-language questions.

## Demo Framing

TempoLog is presented as a lightweight video editing assistant:

> Before editing, TempoLog creates a semantic guide track over the video. This guide track tells the editor what actions happen, when they happen, and what evidence supports each action.

The action timeline is not the final edited video. It is a guide layer that helps users navigate and decide what to cut, keep, or inspect.

## Why This Is An NLP Project

The main intelligence is text and language processing:

1. Captions convert visual frames into natural language observations.
2. Parsing trees and SRL extract structured actions from captions.
3. Normalization maps different wording into canonical predicates.
4. Temporal merging converts frame-level predicates into event spans.
5. Temporal RAG retrieves time-grounded evidence packets.
6. VLM is used only as verification when text evidence is uncertain.

The VLM is not the main system. It supports the NLP pipeline by checking uncertain moments.

## System Workflow

```text
Video
  -> Frame sampling
  -> Caption generation
  -> Dependency parsing / SRL
  -> Action predicates
  -> Temporal event merging
  -> Action timeline
  -> Temporal RAG retrieves evidence windows
  -> VLM verifies uncertain windows
```

## Demo Scenario

A user uploads a short video.

TempoLog generates a semantic action timeline:

```text
00:01 - 00:04   person enters room
00:06 - 00:11   person holds cup
00:12 - 00:18   person washes dish
00:19 - 00:24   person cleans counter
00:25 - 00:29   person leaves room
```

The user can click or select an action to jump to that moment in the video.

The user can also ask:

```text
When does the person wash dishes?
How many main activities happen?
Show moments where the person holds an object.
```

TempoLog answers with timestamps, confidence, and evidence.

## Key Differentiator

TempoLog is not just video captioning.

Video captioning produces isolated descriptions. TempoLog builds a structured temporal memory:

```text
caption text -> parsed action -> logical predicate -> event span -> searchable timeline
```

This makes the output more explainable, searchable, and useful for editing.

## Presentation Flow

### 1. Open With The Pain

> A normal video editor shows time, but not meaning. If I want the moment where someone washes dishes or holds a cup, I still need to scrub manually.

### 2. Introduce TempoLog

> TempoLog adds a semantic action guide track to video. It uses NLP parsing to turn captions into structured actions, then builds a searchable timeline.

### 3. Show The Pipeline

```text
caption: "a person is washing dishes at the sink"
parse/SRL: person -> washing -> dishes
predicate: wash(person, dish)
event span: 00:12 - 00:18
timeline segment: wash dish
```

### 4. Show The Timeline

Explain that the timeline is generated automatically from parsed actions, not manually labeled.

### 5. Show Querying

Ask a natural-language question and show that TempoLog returns a timestamped answer with evidence.

### 6. Explain Temporal RAG + VLM Verification

> Temporal RAG retrieves the most relevant action window and nearby captions/events. If the text evidence is weak, a VLM checks selected frames from that window.

This keeps NLP as the core method while using vision as a verification fallback.

## What The Audience Should Remember

TempoLog adds a semantic layer to video.

Instead of only showing a raw timeline, it shows an action timeline built from NLP parsing and temporal reasoning.
