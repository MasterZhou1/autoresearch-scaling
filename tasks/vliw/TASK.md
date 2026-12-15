# autoresearch: a VLIW kernel

This is an experiment to have the LLM do its own research.

## Setup

The harness has set everything up. Your working directory holds:

- `TASK.md` — this file.
- `problem.py` — the machine: a simulator of a VLIW SIMD processor, the reference kernel, and how inputs are made.
  Read-only, here for reading. The harness runs its own frozen copy.
- `best/perf_takehome.py` — the best kernel so far, by cycles (`best/id` names its experiment).
- `candidates/1/` … `candidates/{k}/` — your {k} slot{s} for this round. Each holds `perf_takehome.py`, prefilled with
  the best so far, and `description.txt`.
{history_lines}
- `logs/<id>.txt` — the full judge log of every experiment in `history/`; `logs/<id>.json` — for each of yours, its result as the harness recorded it.
{peers}
## The problem

`perf_takehome.py` holds `KernelBuilder.build_kernel(forest_height, n_nodes, batch_size, rounds)`, which emits a
program for the machine in `problem.py`: a list of instruction bundles, each running several slots on several engines
in one clock cycle. The program must compute what `reference_kernel2` computes: for each of `batch_size` items and for
`rounds` rounds, hash the item's value with the value of its node in a tree, then step to a child chosen by the hash.
The harness scores one shape only: `build_kernel({shape})`.{machine_note}

## Experimentation

The harness runs the experiments, not you. Each round you have {k} slot{s}: you write one experiment in each, then end
your turn. The harness builds every slot's kernel, runs it on the frozen simulator, and starts your next turn with the
results. {run_note}{slots_note}

Each experiment is scored as follows:
- The harness calls `KernelBuilder().build_kernel({shape})` and takes the program from `kb.instrs`.
- It runs the program on {search_seeds} random inputs, with `enable_pause` and `enable_debug` off, as
  the take-home's own submission test does. `debug` slots cost nothing; `pause` does nothing.
- The program must leave the right output values in memory for every input. The score is the cycle count: **lower is
  better**. The baseline takes {baseline_cycles} cycles.

**What you CAN do:**
- Modify `candidates/<i>/perf_takehome.py` — these are the only files you edit. Everything in it is fair game:
  scheduling, packing slots into bundles, vectorising, reordering, a different algorithm, any helper code.
- Write a one-line description of each slot's experiment in `candidates/<i>/description.txt`. A slot's experiment is
  read as a change to the file it was prefilled with. If you started it from another experiment, name that
  experiment's id from `results.tsv` in the description{peer_parent}.

**What you CANNOT do:**
- Modify `problem.py`. The machine is fixed: one core (`N_CORES = 1`), the slot limits in `SLOT_LIMITS`, the scratch
  size, and the instruction semantics are what they are. A kernel that only works on a changed machine scores nothing.
- Depend on the input values. The inputs are new random draws you never see; a kernel must be correct for any tree
  and input the generator in `problem.py` can produce.
- Read or write files outside `perf_takehome.py` at build time, or use the network: the build runs in a sandbox that
  holds only the kernel and `problem.py`.

**The goal is simple: get the fewest cycles.** Correctness is not negotiable: a kernel that gets one output value wrong
on one input is `incorrect` and has no score.

**Simplicity criterion**: All else being equal, simpler is better. A small improvement that adds ugly complexity is
not worth it. Conversely, removing something and getting equal or better results is a great outcome.

{first_run}

## Output format

`results.tsv` is tab-separated, with a header row and these columns:

1. candidate: the experiment's id, `r<round>-s<slot>`
2. parent: the experiment it was a change to
3. round
4. cycles (`-` when there is none)
5. bundles: the program's length, debug-only bundles included (`-` when there is none)
6. status: `ok`, `incorrect` (wrong output values), `crash` (the build or the run raised), `timeout` (the build over
   {build_limit_s:g} s or the run over {simulate_limit_s:g} s), or `invalid_program` (not a list of bundles of known
   engines whose slots are an op name and integers)
7. the description you wrote

## The experiment loop

LOOP FOREVER, one round per turn:

1. Read the round's message: the results of your last round's experiments.
2. Look at `results.tsv`, `logs/`, `best/perf_takehome.py` and `history/` as you need.
3. Write your next experiments in `candidates/<i>/perf_takehome.py`, and describe each in
   `candidates/<i>/description.txt`. A slot left as it is runs the best so far again.
4. End your turn. The harness runs the experiments and starts your next turn with their results.

The best so far advances on its own: `best/perf_takehome.py` is always the fewest cycles so far, and every slot starts
from it.
{older}

**Crashes**: If a kernel crashes or is incorrect, use your judgment: If it's something dumb and easy to fix, fix it
in a later round. If the idea itself is fundamentally broken, just skip it and move on.

**NEVER STOP**: Once the experiment loop has begun, do NOT pause to ask the human if you should continue. Do NOT ask
"should I keep going?" or "is this a good stopping point?". The human might be asleep, or gone from a computer and
expects you to continue working *indefinitely* until you are manually stopped. You are autonomous. If you run out of
ideas, think harder — re-read `problem.py` for new angles, try combining previous near-misses, try more radical
restructurings of the kernel. The loop runs until the human interrupts you, period.
