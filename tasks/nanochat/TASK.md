# autoresearch

This is an experiment to have the LLM do its own research.

## Setup

The harness has set everything up. Your working directory holds:

- `TASK.md` — this file.
- `prepare.py` — fixed constants, data prep, tokenizer, dataloader, evaluation. Read-only, here for reading.
- `pyproject.toml` — the packages train.py may use.
- `best/train.py` — the best `train.py` so far, by val_bpb (`best/id` names its experiment).
- `candidates/1/` … `candidates/{k}/` — your {k} slot{s} for this round. Each holds `train.py`, prefilled with the
  best so far, and `description.txt`.
{history_lines}
- `logs/<id>.txt` — the full log of every experiment in `history/`; `logs/<id>.json` — for each of yours, its result as the harness recorded it.
{peers}
## Experimentation

Each experiment runs on a single GPU. The training script runs for a **fixed time budget of 5 minutes** (wall clock
training time, excluding startup/compilation).

The harness runs the experiments, not you. Each round you have {k} slot{s}: you write one experiment in each, then end
your turn. The harness trains every slot's `train.py`, each on its own GPU, and starts your next turn with their
results. You cannot run training yourself: there is no GPU and no data in your working directory.{slots_note}

**What you CAN do:**
- Modify `candidates/<i>/train.py` — these are the only files you edit. Everything is fair game: model architecture,
  optimizer, hyperparameters, training loop, batch size, model size, etc.
- Write a one-line description of each slot's experiment in `candidates/<i>/description.txt`. A slot's experiment is
  read as a change to the `train.py` it was prefilled with. If you started it from another experiment, name that
  experiment's id from `results.tsv` in the description{peer_parent}.

**What you CANNOT do:**
- Modify `prepare.py`. It is read-only. It contains the fixed evaluation, data loading, tokenizer, and training
  constants (time budget, sequence length, etc). The harness runs its own copy.
- Install new packages or add dependencies. You can only use what's already in `pyproject.toml`.
- Modify the evaluation harness. The `evaluate_bpb` function in `prepare.py` is the ground truth metric.

**The goal is simple: get the lowest val_bpb.** Since the time budget is fixed, you don't need to worry about training
time — it's always 5 minutes. Everything is fair game: change the architecture, the optimizer, the hyperparameters,
the batch size, the model size. The only constraint is that the code runs without crashing and finishes within the
time budget.

**VRAM** is a soft constraint. Some increase is acceptable for meaningful val_bpb gains, but it should not blow up
dramatically.

**Simplicity criterion**: All else being equal, simpler is better. A small improvement that adds ugly complexity is
not worth it. Conversely, removing something and getting equal or better results is a great outcome — that's a
simplification win. When evaluating whether to keep a change, weigh the complexity cost against the improvement
magnitude. A 0.001 val_bpb improvement that adds 20 lines of hacky code? Probably not worth it. A 0.001 val_bpb
improvement from deleting code? Definitely keep. An improvement of ~0 but much simpler code? Keep.

{first_run}

## Output format

Once the script finishes it prints a summary like this:

```
---
val_bpb:          0.997900
training_seconds: 300.1
total_seconds:    325.9
peak_vram_mb:     45060.2
mfu_percent:      39.80
total_tokens_M:   499.6
num_steps:        953
num_params_M:     50.3
depth:            8
```

The harness records it for you. `results.tsv` is tab-separated, with a header row and these columns:

1. candidate: the experiment's id, `r<round>-s<slot>`
2. parent: the experiment it was a change to
3. round
4. val_bpb (`-` when there is none)
5. peak memory in GB (`-` when there is none)
6. status: `ok`, `crash`, `timeout` (over {limit_min:g} minutes in all), or `worker_died` (the GPU's process died; not
   your code's fault unless it killed the process)
7. the description you wrote

## The experiment loop

LOOP FOREVER, one round per turn:

1. Read the round's message: the results of your last round's experiments.
2. Look at `results.tsv`, `logs/`, `best/train.py` and `history/` as you need.
3. Write your next experiments: tune `candidates/<i>/train.py` with an experimental idea by directly hacking the code,
   and describe it in `candidates/<i>/description.txt`. A slot left as it is runs the best so far again.
4. End your turn. The harness runs the experiments and starts your next turn with their results.

The best so far advances on its own: `best/train.py` is always the lowest val_bpb so far, and every slot starts from it.
{older}

**Crashes**: If a run crashes (OOM, or a bug, or etc.), use your judgment: If it's something dumb and easy to fix (e.g.
a typo, a missing import), fix it in a later round. If the idea itself is fundamentally broken, just skip it and move
on.

**NEVER STOP**: Once the experiment loop has begun, do NOT pause to ask the human if you should continue. Do NOT ask
"should I keep going?" or "is this a good stopping point?". The human might be asleep, or gone from a computer and
expects you to continue working *indefinitely* until you are manually stopped. You are autonomous. If you run out of
ideas, think harder — read papers referenced in the code, re-read the in-scope files for new angles, try combining
previous near-misses, try more radical architectural changes. The loop runs until the human interrupts you, period.
