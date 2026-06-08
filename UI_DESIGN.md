# TempoLog UI Design

## Design Goal

Create a minimal, clean first-time user experience for exploring a video through an NLP-generated action timeline.

The UI should feel like a lightweight video editor, but the main feature is the semantic action guide track.

## Product Positioning

TempoLog Editor is not a full editing suite. It is a semantic video navigation and analysis tool.

The UI should answer three questions quickly:

1. What is happening in the video?
2. When does each action happen?
3. Why does the system believe that action happened?

## Layout

```text
+--------------------------------------------------------------+
| TempoLog Editor                                      [Export] |
+--------------------------------------------------------------+
|                                                              |
|  +------------------------------+  +----------------------+  |
|  |                              |  | Ask about this video |  |
|  |         Video Player         |  | +------------------+ |  |
|  |                              |  | | When does...     | |  |
|  |      [00:12 / 00:30]         |  | +------------------+ |  |
|  |                              |  | [Ask]                |  |
|  +------------------------------+  |                      |  |
|                                    | Answer               |  |
|                                    | 00:12-00:18          |  |
|                                    | person washes dish   |  |
|                                    | Confidence: 0.82     |  |
|                                    +----------------------+  |
|                                                              |
+--------------------------------------------------------------+
| Action Timeline                                              |
|                                                              |
|  00:00 ------------------------------------------- 00:30     |
|        [enter] [hold cup] [wash dish] [clean] [leave]        |
|                                                              |
+--------------------------------------------------------------+
| Selected Action                                              |
|                                                              |
|  Action: wash(person, dish)                                  |
|  Time: 00:12 - 00:18                                         |
|  Source: SRL parsing + temporal merge                        |
|  Evidence:                                                   |
|  - 00:13 Caption: person is washing dishes at the sink        |
|  - 00:15 Event: wash(person, dish)                           |
|  Verification: Temporal RAG + VLM if confidence is low        |
+--------------------------------------------------------------+
```

## Main Screens

### 1. Upload / Start Screen

Purpose: make the first step obvious.

```text
TempoLog Editor

Upload a video to generate an NLP action timeline.

[ Choose Video ]

What TempoLog will create:
- captions from video frames
- parsed action predicates
- merged temporal action spans
- searchable action timeline
```

### 2. Processing Screen

Purpose: show the NLP pipeline clearly.

```text
Analyzing video...

[x] Sampling frames
[x] Generating captions
[x] Parsing captions with SRL
[x] Normalizing actions
[ ] Building temporal timeline
[ ] Preparing Temporal RAG evidence
```

### 3. Timeline Screen

Purpose: main demo screen.

Primary zones:

- video player
- action timeline
- natural-language query panel
- selected action evidence panel

The timeline should be the visual center of the demo.

### 4. Evidence Panel

Purpose: make results explainable.

For every selected action, show:

```text
Action
wash(person, dish)

Time span
00:12 - 00:18

Why it was detected
SRL extracted "person washing dishes" from captions.

Evidence
00:13 Caption: person is washing dishes at the sink
00:15 Predicate: wash(person, dish)
00:12-00:18 Event span: repeated wash predicates merged

Confidence
0.82

Verification
Text evidence is strong. VLM verification not needed.
```

If confidence is weak:

```text
Verification
Temporal RAG found a candidate action window.
VLM checked selected frames from this window.
Result: visually confirmed.
```

## Interaction Design

### Click Action Segment

When user clicks an action segment:

- video jumps to start time
- selected action panel updates
- evidence appears
- query panel remains available

### Ask Question

When user asks a question:

```text
Query: When does the person wash dishes?
```

System returns:

```text
Answer
The person washes dishes from 00:12 to 00:18.

Route
Temporal RAG

Evidence
- Event: wash(person, dish), 00:12-00:18
- Caption: person is washing dishes at the sink
```

### Activity Summary

For questions like:

```text
How many main activities happen?
```

The UI should answer from timeline events, not raw caption RAG:

```text
Main activities detected: 5

1. enter room       00:01-00:04
2. hold cup         00:06-00:11
3. wash dish        00:12-00:18
4. clean counter    00:19-00:24
5. leave room       00:25-00:29
```

## Visual Style

Use a minimal, clean style:

- white or near-white background
- dark gray text
- one accent color for active action segments
- soft borders
- generous spacing
- no decorative graphics
- no complex controls

Recommended colors:

```text
Background:      #FAFAF8
Panel:           #FFFFFF
Text:            #1F2933
Muted text:      #6B7280
Border:          #E5E7EB
Accent:          #2563EB
Positive:        #16A34A
Warning:         #D97706
```

## Typography

Use simple readable fonts:

```text
UI font: Inter, system-ui, sans-serif
Mono font: JetBrains Mono, Menlo, monospace
```

Use monospace only for predicates, timestamps, and evidence records.

## Content Rules

Keep labels short and obvious:

- Use "Action Timeline", not "Temporal Predicate Visualization".
- Use "Evidence", not "Retrieval Packet".
- Use "Verified", not "VLM fallback succeeded".
- Use "Text evidence is weak", not "low packet confidence".

The implementation can still use technical terms internally, but the UI should be beginner-friendly.

## Demo-Friendly Design Rules

1. The user should understand the screen in under 5 seconds.
2. The timeline should always be visible.
3. Every answer should include timestamps.
4. Every answer should include evidence.
5. VLM should be described as verification, not the main method.
6. The UI should highlight NLP steps: parsing, predicates, event spans, Temporal RAG.

## Best Demo Message

> This timeline is generated from language structure. We parse captions into actions, normalize them into predicates, merge them over time, and use Temporal RAG plus VLM verification when the evidence is uncertain.
