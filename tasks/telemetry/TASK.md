# autoresearch: lossless compression of telemetry logs

This is an experiment to have the LLM do its own research.

## Setup

The harness has set everything up. Your working directory holds:

- `TASK.md` — this file.
- `best/solver.py` — the best codec so far, by mean packed bytes (`best/id` names its experiment).
- `candidates/1/` … `candidates/{k}/` — your {k} slot{s} for this round. Each holds `solver.py`, prefilled with the
  best so far, and `description.txt`.
{history_lines}
- `logs/<id>.txt` — the full judge log of every experiment in `history/`; `logs/<id>.json` — for each of yours, its result as the harness recorded it.
{peers}
## The problem

A fleet of D devices (4 to 24) writes a log of 4,096 records, sorted by time. A record is 14 bytes, little-endian:

| Bytes | Field | Meaning |
|---|---|---|
| 0 | `dev` | device id |
| 1–4 | `ts` | uint32 milliseconds. Each device reports about once per period of its own, with jitter, and sometimes misses reports |
| 5–6 | `seq` | uint16, the device's report counter; missed reports count; it wraps |
| 7–8 | `temp` | int16; drifts from one report of a device to its next |
| 9–10 | `load` | uint16; follows the device's temp, with noise |
| 11 | `state` | bits 0–2 the device's mode (changes rarely), bit 7 an alarm that depends on temp, the rest 0 |
| 12–13 | `chk` | Fletcher-16 of bytes 0–11 |

Every log has its own devices and parameters. You never see a log.

`solver.py c` reads a log on stdin and writes a packed form to stdout. `solver.py d` reads the packed form and must
write the log back byte for byte. The two run in separate sandboxes; only the packed bytes pass between them.

**Score:** the mean packed bytes over {search_seeds} logs, the same for every experiment. **Lower is better.** If one
log does not come back exactly, the experiment is `incorrect` and has no score.

**Limits:** {cpu_limit_s} CPU seconds for each of `c` and `d`, Python's start included; {memory_mib} MiB; one file of
at most 200 KB ({max_source_bytes} bytes); imports only from {imports} (no `zlib`, `bz2`, `lzma`).

The coder and decoder must make identical model decisions; prefer integer arithmetic for probabilities. Each log's
line in `logs/<id>.txt` gives its packed bytes, CPU seconds of `c` and `d`, status, and the last 200 characters `c`
wrote to stderr. Use these to measure the data.

## Experimentation

The harness runs the experiments, not you. Each round you have {k} slot{s}: you write one experiment in each, then end
your turn. The harness runs every slot's codec on the logs and starts your next turn with the results. You cannot
run code yourself.{slots_note}

Each experiment is scored as follows:
- Before anything runs, the harness checks `solver.py`: one file of at most {max_source_bytes} bytes, UTF-8 Python 3
  that parses, importing only the modules above (and their submodules), with no dynamic import or code execution
  (`__import__`, `importlib`, `exec`, `eval`, `compile`, `globals`, `vars`, `sys.modules`, `__builtins__`). The
  check reads names, not meaning: these names are refused anywhere in the file, your own variables and functions
  included (a variable called `vars`, any attribute called `.modules`), and so is `from __future__ import ...`. A
  file that fails is `invalid_program` and no log runs.
- For each of {search_seeds} logs from the generator, the harness runs `python3 solver.py c` with the log on stdin,
  then `python3 solver.py d` with `c`'s stdout on stdin, each in a fresh sandbox (CPython, the standard library; each
  log names the version). They are the same logs for every experiment, and you never see them.
- Nothing else is passed: no seed, no clock, no file. Each call runs in a sandbox with no network, where it can write
  only in `/tmp`, and each call's `/tmp` is its own: nothing `c` writes there reaches `d`.
- Each call has **{cpu_limit_s} CPU seconds**, counted by the operating system for the whole process, Python's start
  included, a wall limit of {wall_limit_s} s, and {memory_mib} MiB of memory.
- The experiment's score is the **mean packed bytes over its logs** (the length of what `c` wrote): **lower is
  better**. Every log must come back byte for byte, with both calls within their limits; if one does not, the
  experiment has no score.

**Determinism.** `d` must repeat every decision `c` made, from the packed bytes alone. So:
- Make every model decision from data both sides have: what has been coded so far, and what `c` wrote into the
  packed form. Never from the clock or CPU time.
- Prefer integer arithmetic for probabilities and model state. Floating point is the same in both calls (the same
  Python on the same machine), but integer code is easier to keep identical.
- Do not depend on the order of a set of objects or on `id()`.
- Use one process and one thread.
- Leave a margin under the CPU limit: a call past it is a `timeout`, whatever it wrote. The log of each experiment
  gives every call's CPU seconds.

**What you CAN do:**
- Modify `candidates/<i>/solver.py` — these are the only files you edit. Everything in it is fair game: the model
  (what each field is predicted from, contexts, per-device state, learned parameters, mixing), the coder, the packed
  layout, any helper code, as long as it is one file of Python 3 with the modules above.
- Write a one-line description of each slot's experiment in `candidates/<i>/description.txt`. A slot's experiment is
  read as a change to the file it was prefilled with. If you started it from another experiment, name that
  experiment's id from `results.tsv` in the description{peer_parent}.

**What you CANNOT do:**
- Import anything but the modules above, or read or write files beyond stdin, stdout, stderr and `/tmp`.
- Depend on the logs. They are new random draws you never see; a codec must restore any log the generator can make.

**The goal is simple: get the lowest mean packed bytes.** A codec that restores one log wrongly, crashes or runs past
its limit on one log has no score.

**Simplicity criterion**: All else being equal, simpler is better. A small improvement that adds ugly complexity is
not worth it. Conversely, removing something and getting equal or better results is a great outcome.

{first_run}

## Output format

`results.tsv` is tab-separated, with a header row and these columns:

1. candidate: the experiment's id, `r<round>-s<slot>`
2. parent: the experiment it was a change to
3. round
4. mean_bytes (`-` when there is none)
5. max_cpu_s: the most CPU seconds any call of `c` or `d` took (`-` when there is none)
6. status: `ok`, `incorrect` (a log did not come back byte for byte), `invalid_program` (the file was refused before
   it ran: its size, its imports), `crash` (a call raised or exited nonzero), or `timeout` (a call past its CPU or
   wall limit)
7. the description you wrote

An experiment's judge log (`logs/<id>.txt`) has one line per telemetry log: its packed bytes, the CPU seconds of `c`
and of `d`, its status and error (for an `incorrect` one, where the bytes first differ). Then come the last 200
characters each log's `c` wrote to stderr; for a call that failed (crashed or timed out), the last 1,000 characters
of its stderr; and for an `incorrect` log, also the last 200 of `d`'s.

## The experiment loop

LOOP FOREVER, one round per turn:

1. Read the round's message: the results of your last round's experiments.
2. Look at `results.tsv`, `logs/`, `best/solver.py` and `history/` as you need.
3. Write your next experiments in `candidates/<i>/solver.py`, and describe each in `candidates/<i>/description.txt`.
   A slot left as it is runs the best so far again.
4. End your turn. The harness runs the experiments and starts your next turn with their results.

The best so far advances on its own: `best/solver.py` is always the lowest mean packed bytes so far, and every slot
starts from it.
{older}

**Crashes**: If a codec crashes, times out or restores a log wrongly, use your judgment: If it's something dumb and
easy to fix, fix it in a later round. If the idea itself is fundamentally broken, just skip it and move on.

**NEVER STOP**: Once the experiment loop has begun, do NOT pause to ask the human if you should continue. Do NOT ask
"should I keep going?" or "is this a good stopping point?". The human might be asleep, or gone from a computer and
expects you to continue working *indefinitely* until you are manually stopped. You are autonomous. If you run out of
ideas, think harder — re-read the rules for new angles, try combining previous near-misses, try more radical
restructurings of the codec. The loop runs until the human interrupts you, period.
