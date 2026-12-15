# autoresearch: AtCoder Heuristic Contest 014, RectJoin

This is an experiment to have the LLM do its own research.

## Setup

The harness has set everything up. Your working directory holds:

- `TASK.md` — this file.
- `best/solver.py` — the best solver so far, by mean score (`best/id` names its experiment).
- `candidates/1/` … `candidates/{k}/` — your {k} slot{s} for this round. Each holds `solver.py`, prefilled with the
  best so far, and `description.txt`.
{history_lines}
- `logs/<id>.txt` — the full judge log of every experiment in `history/`; `logs/<id>.json` — for each of yours, its result as the harness recorded it.
{peers}
## The problem

This is the problem of AtCoder Heuristic Contest 014 ("RectJoin", 2022), as the contest stated it.

RectJoin is a single-player game on square grid paper. The grid points are (x, y) with 0 <= x, y <= N-1; (0, 0) is
the lower left corner, x grows to the right and y upwards. At the start, M grid points hold dots. A move chooses four
grid points p1, p2, p3, p4 such that p1 holds no dot, p2, p3 and p4 hold dots, and:

1. p1 p2 p3 p4, connected in this order, form a rectangle whose sides are parallel to the axes or inclined at 45
   degrees;
2. no dot other than p2, p3 and p4 lies on the rectangle's perimeter;
3. the perimeter shares no segment of positive length with the perimeter of any rectangle drawn before (crossing or
   touching at points is allowed).

The move places a new dot at p1 and draws the rectangle's perimeter. Make as many moves as you like, in order.

More of the rules:
- p1 must lie on the grid, 0 <= x, y <= N-1.
- A point that got a dot cannot be p1 again, but any dot may be p2, p3 or p4 of later moves, any number of times.
- p1 may lie on the perimeter of a rectangle drawn before.
- The four points may go clockwise or counterclockwise; p1 is always the new dot.

**The score of a case.** Let c = (N-1)/2, and give each grid point the weight w(x, y) = (x-c)^2 + (y-c)^2 + 1, so
points far from the centre weigh more. Let S be the sum of w over all N^2 grid points, and Q the set of points holding
a dot at the end (the initial ones included). The case's score is

    round(10^6 * (N^2 / M) * (sum of w over Q) / S)

An output that cannot be parsed, or that has an illegal move anywhere, is `invalid_output`.

**The input** (stdin):

```
N M
x_1 y_1
...
x_M y_M
```

- N is odd, 31 <= N <= 61. N = 2 * rand(15, 30) + 1, with rand(L, U) uniform on the integers L to U.
- M = rand(N, floor(N^2 / 12)).
- The M dots are distinct grid points chosen uniformly at random among those with floor(N/4) <= x, y <= floor(3N/4).

**The output** (stdout): K, the number of moves, then one line per move in the order they are made:

```
K
x1 y1 x2 y2 x3 y3 x4 y4
...
```

where (x1, y1) is p1, the new dot, and the rest are p2, p3, p4.

## Experimentation

The harness runs the experiments, not you. Each round you have {k} slot{s}: you write one experiment in each, then end
your turn. The harness runs every slot's solver on the cases and starts your next turn with the results. You cannot
run code yourself.{slots_note}

Each experiment is scored as follows:
- The harness runs `solver.py` with Python 3 (CPython, standard library only; each log names the version) once per
  case, on {search_seeds} cases from the official generator. They are the same cases for every experiment, and you
  never see them.
- Each run gets its case on stdin and a seed in the environment variable `SEED` (an integer). Nothing else is passed.
  It runs in a sandbox with no network, where it can write only in `/tmp`.
- Each case has **{cpu_limit_s} CPU seconds** (the contest's time limit), counted by the operating system for the
  whole process, Python's start included, a wall limit of {wall_limit_s} s, and {memory_mib} MiB of memory.
- The experiment's score is the **mean score over its cases**: **higher is better**. Every case must end within its
  limits with a legal output; if one does not, the experiment has no score.

**Determinism.** Every score must be reproducible: run again, the same solver must print the same output for the same
case and seed. So:
- Seed every random choice from `SEED` (for example `random.Random(int(os.environ['SEED']))`).
- Bound your work by counts (iterations, nodes expanded), or at most by CPU time (`time.process_time()`). Never by
  the wall clock (`time.time()`, `time.perf_counter()`, `time.monotonic()`): wall time depends on what else the
  machine runs. CPU time varies a little between runs, so a counted bound is the exactly reproducible one.
- Do not depend on the order of a set of objects or on `id()`.
- Use one process and one thread; no `multiprocessing`, `threading` or `subprocess`.
- Leave a margin under the CPU limit: a case past it is a `timeout`, whatever it printed. The log of each experiment
  gives every case's CPU seconds.

**What you CAN do:**
- Modify `candidates/<i>/solver.py` — these are the only files you edit. Everything in it is fair game: the move
  ordering, candidate generation, search (greedy, beam, annealing over the order of moves, ...), data structures,
  parameters that depend on N and M, any helper code, as long as it is one file of Python 3 with its standard library.
- Write a one-line description of each slot's experiment in `candidates/<i>/description.txt`. A slot's experiment is
  read as a change to the file it was prefilled with. If you started it from another experiment, name that
  experiment's id from `results.tsv` in the description{peer_parent}.

**What you CANNOT do:**
- Use anything but Python's standard library, or read or write files beyond stdin, stdout, stderr and `/tmp`.
- Depend on the cases. They are new random draws you never see; a solver must play any case the generator can make.

**The goal is simple: get the highest mean score.** A solver that prints one illegal move, crashes or runs past its
limit on one case has no score.

**Simplicity criterion**: All else being equal, simpler is better. A small improvement that adds ugly complexity is
not worth it. Conversely, removing something and getting equal or better results is a great outcome.

{first_run}

## Output format

`results.tsv` is tab-separated, with a header row and these columns:

1. candidate: the experiment's id, `r<round>-s<slot>`
2. parent: the experiment it was a change to
3. round
4. mean_score (`-` when there is none)
5. max_cpu_s: the most CPU seconds any case took (`-` when there is none)
6. status: `ok`, `invalid_output` (a case's output could not be parsed or had an illegal move), `crash` (a case's run
   raised or exited nonzero), or `timeout` (a case past its CPU or wall limit)
7. the description you wrote

A log (`logs/<id>.txt`) lists every case: its N and M, status, score, number of moves, CPU seconds and error, then the
end of what each case wrote to stderr (a short tail for an ok case, a longer one for a failed case).

## The experiment loop

LOOP FOREVER, one round per turn:

1. Read the round's message: the results of your last round's experiments.
2. Look at `results.tsv`, `logs/`, `best/solver.py` and `history/` as you need.
3. Write your next experiments in `candidates/<i>/solver.py`, and describe each in `candidates/<i>/description.txt`.
   A slot left as it is runs the best so far again.
4. End your turn. The harness runs the experiments and starts your next turn with their results.

The best so far advances on its own: `best/solver.py` is always the highest mean score so far, and every slot starts
from it.
{older}

**Crashes**: If a solver crashes, times out or prints an illegal move, use your judgment: If it's something dumb and
easy to fix, fix it in a later round. If the idea itself is fundamentally broken, just skip it and move on.

**NEVER STOP**: Once the experiment loop has begun, do NOT pause to ask the human if you should continue. Do NOT ask
"should I keep going?" or "is this a good stopping point?". The human might be asleep, or gone from a computer and
expects you to continue working *indefinitely* until you are manually stopped. You are autonomous. If you run out of
ideas, think harder — re-read the rules for new angles, try combining previous near-misses, try more radical
restructurings of the solver. The loop runs until the human interrupts you, period.
