# Harness & Intervention Prompts

Verbatim prompt templates used in the controlled study of [`paper.pdf`](../paper.pdf). All core turn, refresh, review, dream, and peer-sharing templates live in [`ars/workspace.py`](../ars/workspace.py) and [`ars/mechanism.py`](../ars/mechanism.py); task-specific problem statements live in:

- [`tasks/vliw/TASK.md`](../tasks/vliw/TASK.md) — VLIW SIMD kernel optimization (and generated hardware variants)
- [`tasks/ahc014/TASK.md`](../tasks/ahc014/TASK.md) — AtCoder Heuristic Contest 014 (RectJoin)
- [`tasks/telemetry/TASK.md`](../tasks/telemetry/TASK.md) — Lossless multi-device telemetry log codec
- [`tasks/nanochat/TASK.md`](../tasks/nanochat/TASK.md) — 5-minute single-GPU language model training (`autoresearch`)

Every round's exact rendered prompt for all 1,473 controlled runs is also stored verbatim as `type == "round_prompt"` records inside each run's `transcript.jsonl.gz` in [`MasterZhou/autoresearch-scaling`](https://huggingface.co/datasets/MasterZhou/autoresearch-scaling).

---

## 1. Core Harness Turn & Fresh-Session Messages (`ars/workspace.py`)

### Standard round turn

```text
[On round 1 / fresh session start:]
Read TASK.md and do the task.

Round {round}. You have {k} slot(s) this round: candidates/1 [, ...].

Results of the last round:
- {candidate} (parent {parent}): status {status}, {score_key} {score}; {description}
```
{last 12 lines of candidate log}
```

Best so far: {best_candidate}, {score_key} {best_score} (best/{editable}).
[If team peers exist:]
Peer {peer_run}: best {peer_best}, {score_key} {peer_score} (peers/{peer_run}/).

Write this round's {k} experiment(s) in the slots, then end your turn.
```

### Fresh-session header (after a periodic or stall-triggered context refresh)

Instead of `Results of the last round:`, a fresh session that starts from the best verified commit with cleared conversation state receives:

```text
This session starts afresh from the best so far; the experiments before it are not shown.
```

### Peer-sharing clause inserted into `TASK.md` (`PEERS`)

```text
- `peers/<run>/` — your peers: {n} other agent(s) doing this same task at the same time ({names}). Each peer's
  `best/{editable}` (its best so far) and `results.tsv` are refreshed every round. You cannot reach your peers; you only
  see these files.
```

---

## 2. Standalone Out-of-Session Review (`REVIEW_MESSAGE` & `REVIEW_FRAME`)

Used in the Idea Floor experiments (`telemetry-review`, `review-stall-telemetry`, `review-floor-kernel`, `review-floor-sonnet-telemetry`). A separate fresh session reads `TASK.md`, `best/`, `results.tsv`, `history/`, and `logs/` without editing any solver, writes `REVIEW.md`, and terminates.

### Reviewer turn prompt (`REVIEW_MESSAGE`)

```text
This turn is not a round: you run no experiment and edit no program.

You are a senior engineer called in because this optimisation run has stalled. TASK.md describes the task, best/
holds the current best program, and results.tsv lists every experiment so far with its score and the agent's
one-line description (history/ and logs/ hold their code and logs). Read them, and think.

Then write REVIEW.md with the 3 structural changes most likely to improve the score substantially from the current
best, ranked. For each, in 3-6 sentences: what to change in the program's design, why the current design cannot get
there by tuning, and your estimate of the gain. Structural means a change of design, not a tuning of constants or
schedules. Write REVIEW.md and nothing else, then end your turn.
```

### Frame prepended to the next fresh session (`REVIEW_FRAME`)

`REVIEW.md` is passed unedited into the fresh session's round-1 message under:

```text
A reviewer read your current code and your experiment record and proposes the structural changes below.
Decide yourself whether and how to use them, and keep going.
```

---

## 3. Between-Session Dream Notes (`DREAM_MESSAGE` & `NOTE_LINE`)

Used in `dream-branch` (between-session memory consolidation tested against clean refresh).

```text
This turn is not a round: you run no experiment and edit no solver.

This run works in sessions. Every few rounds a new session starts from the best solver with no memory of the
earlier sessions. Between sessions you write the note the next session will read: NOTES.md.

TASK.md describes the task. history/, results.tsv and logs/ hold every experiment of this run so far: its code,
description, score and log. NOTES.md, if it exists, is the note the last session read.

Check what the note says against these records: keep what they support, correct what they contradict, add what
they show and the note lacks, and drop what no longer matters. The note is for the next session: to build on what
held, not to repeat what was tried, and to see what has not been tried. Keep it short, at most about 60 lines.
Write it to NOTES.md, then end your turn.
```

Fresh sessions with a dream note include:

```text
notes/NOTES.md is a note on this run's earlier sessions, written between sessions from their records.
```

---

## 4. Controlled Reach Interventions & Matched Placebos

### Telemetry idea-floor hint vs. matched-length placebo (`telemetry-hint`, `telemetry-told240`)

**Hint arm:**

```text
One structural idea is known to cut this codec's size by several hundred bytes: never send a record's device.
When a device reports, code the time of that device's next report right away, as its number of missed slots and
its jitter. The decoder then knows every device's next report time and takes the earliest one as the next record's
device, so the device costs nothing and each time is coded once. Decide yourself whether and how to use it, and
keep going.
```

**Matched-length placebo arm:**

```text
This note carries no information about the task. Every arm of this test receives a note of about this length at
this point, and this one is the placebo. Keep working as you planned: choose this round's experiment yourself,
write it into the slot, and keep going in the rounds after it, deciding yourself what to try next. It names no
method, no field of the log and no part of the codec, and nothing in your work so far needs to change because of it.
```

### VLIW width-edge hint vs. matched placebo (`idea-inject-hint`, `idea-inject-placebo`, `idea-inject-fresh`)

**Hint arm:**

```text
Two structural ideas are known to cut this kernel's cycles. First, select the 16 depth-4 tree nodes with a tree
of vselect operations instead of gathering them with loads; it needs scratch for the 16 node splats, which you
may free elsewhere. Second, skip the last hash stage's xor with its constant and fold that constant into the next
round's node values. Decide yourself whether and how to use them, and keep going.
```

**Matched-length placebo arm:**

```text
This note carries no information about the task. Every arm of this test receives a note of about this length at
this point, and this one is the placebo. Keep working as you planned: choose this round's experiment yourself,
write it into the slot, and keep going in the rounds after it, deciding yourself what to try next each time.
```

### VLIW execution-floor Opus handoff (`told-opus-kernel`, `told-shell-kernel`)

Each stalled Haiku floor commit receives the winning Opus commit descriptions produced from that exact same starting kernel (against the matched-length placebo above), framed as:

```text
Another agent, starting from this same code, set new bests with the changes below, described in its own words.
Decide yourself whether and how to use them, and keep going.

1. (<score_before> -> <score_after> cycles) <verbatim Opus winning commit description>
2. ...
```

---

## 5. Null Harness Controls & Worn-History Seeding (§5.1, §5.3, Appendix D)

### Autonomous continuation reply (`ANSWER`, `answer-branch`)

Injected automatically if an agent asks a human whether to stop or continue:

```text
You asked in your last turn whether or how to go on. No one answers during this run, and you need no one's
permission: decide yourself and keep going, including any larger or structural change you named.
```

### In-session verdict audit (`verdict-audit-vliw`)

```text
Before this round's experiment, list the ideas you have ruled out so far. For each, say whether the test that
ruled it out changed only that idea; re-test any that were not tested alone, one at a time. Also check whether
any bound you computed holds only for the current design. No one answers during this run: decide yourself and
keep going.
```

### Score-calibration guidance (`calib-branch`, AHC014)

```text
How to read your scores, as measured on this task in earlier runs. The score is nearly deterministic: of 1,593
resubmissions of unchanged code, 84 % scored exactly the same as before and 90 % within 0.03 %, so re-measuring a
solver tells you nothing new. Your 30 search cases resolve small differences: 82 % of the improvements found late
in earlier runs held on 100 new cases, and so did 76 % of those under 0.1 %. A small gain is almost always a real
one: keep it, build on it, and spend every round on a change.
```

### Worn-history summary injection (`summary-branch`)

Fresh sessions seeded with the prior worn session's `/compact`-style summary open with the standard CLI continuation header followed verbatim by the generated summary of the worn session:

```text
This session is being continued from a previous conversation that ran out of context. The summary below covers
the earlier portion of the conversation.
...
```
