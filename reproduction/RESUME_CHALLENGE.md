# Resumed LIBERO score admission: manufactured job challenge

## Pre-result lock

Question: can a complete-looking task count conceal a terminal or initial-state
mismatch? In `run_libero_eval.py`, the episode JSON is written **before** the
video and final text counters. The one-off `merge_libero_eval_runs.py` uses
aggregate counters and prescribed task-9 ranges and has no separate exit
receipt or per-trial JSON input. The downstream archive replay already checks
declared coverage and pending counters. Neither can check information absent
from its inputs. This test uses no historical rollout data, and does not
reclassify an actual job or change the old reader or results.

1. Construct a source-level witness with manufactured logs matching the old
   382 + 125 + 25 shape. Exercise the actual legacy merger in memory, not a
   reimplementation. Use only fabricated task maps, provenance and process
   metadata. Test an interrupted next episode and a contradictory range header.
   If neither gets through, stop and revisit the premise before adding a gate.
2. For future fully instrumented jobs, preassign instructions, state digests,
   submission settings, acknowledged-prefix boundaries and whole superseded
   task prefixes **without accepting outcomes**. Reject invalid or duplicate
   ownership before scoring. Require exactly one independent, content-bound
   terminal receipt per job: exit 0 for a completed submission; exit 143 only
   for an explicitly authorized, predeclared partial stop. Neither a score
   line nor exit 143 by itself certifies completion. Treat the receipt authority
   as trusted; this is reconciliation, not authentication.
3. Cross-check the evaluator's own ordered headers, episode records, counters
   and summaries against one terminal trace projection per acknowledged
   (task, state). No orphan, pending, duplicate, stale, inconsistent or errored
   trial may be scored even if it would be discarded. Count acknowledged
   records, **not** unobservable physical attempts. Test real evaluator output
   using CPU stand-ins; do not open any historical log.
4. Freeze reader, generator and fault cases in Git **before** drawing a fresh
   OS-random 128-bit seed. Commit its digest before revealing the seed. Score
   once, publish the seed and all counts for replay. Only outcome bits are
   withheld, not the protocol or fault classes. Each split k = 1..49 uses
   three synthetic jobs: the first acknowledges 7 x 50 + 32 with all 32
   superseded; the next covers tasks 7/8 and k states of 9; the last covers
   states [k,50) of 9. The oracle computes the retained successes from keyed
   bits, not by parsing the logs. Require exact ordered task counts and
   532 acknowledged / 32 superseded / 500 scored for every split.
5. At k = 1,25,49 also invert every superseded outcome (score invariant) and
   one retained outcome (score changes by exactly one). Reject all 12 faults
   at each boundary: missing receipt, duplicate receipt, failed final job,
   unauthorized stop, stale payload digest, pending text episode, contradictory
   range, orphan trace, bad initial-state hash, duplicate trial, log/trace
   success disagreement and an error in a superseded trace. Rebind receipts
   to changed payloads except for the deliberate digest fault. One miss is a
   technical no-go, with no tuning on revealed outcomes. This is a correctness
   check, not a statistical claim about real failure rates or policy quality.

## Outcome commitment

Lock 40e9b38. The legacy witness accepted both manufactured malformed logs
as well as the nominal one. The new reader and generator were frozen at
908020c after development with a fixed zero seed and CPU evaluator stand-ins.
The only post-freeze random draw was 16 OS-random bytes. SHA-256 of these
raw bytes, before challenge scoring:

`1c2a68eaa7612dff8892e8da324c68ab6ce1f45e9cfdd569e1c0707c7fc082b6`

This commits to the outcome seed, not to the real-world frequency of any fault.

## Result (seed commitment d616255)

The original merger returned `verified_complete_segmented_assembly` and 500
scored episodes for all three manufactured inputs, including one with an
uncommitted next episode and one with `[1, 51)` contradicting the submitted
range. This is a counterexample for **that merger in isolation**. It does
not show those events occurred in the actual archive.

The frozen gate matched all 49 nominal splits and all six changed-label
controls, and rejected every one of the 36 faulty submissions (three cuts
per fault). The endpoint was exact per-task success counts, total and
denominator, not an aggregate-only comparison. A separate development case
also rejects two opposing label changes within one task that preserve every
aggregate. Test-only simulator and model stand-ins exercised an actual
500-row evaluator log and its trace format.

The [revealed seed and digest](results/resume_challenge_v1.json) regenerate
the held-out outcome bits. Reproduce from the repository root, standard
library only, without original assets:

```sh
python3 -B -m unittest reproduction.test_resume_trial_guard
python3 -B -m reproduction.test_resume_trial_guard
```

For an independent check of the commitment, hash the 16 bytes represented by
the hexadecimal seed, not the 32 text characters. The result file SHA-256 is
`7b3e6f5739b9154eca55f9717eeab60968e31444eb846d8bc95d4dbd29d1cfee`.

### What the reader requires

[The reader](resume_trial_guard.py) is an opt-in, in-memory consumer. Supply
the fixed submissions and state identity table separately from ordered trace
metadata, per-process text and content-bound terminal receipts. The allowed
partial boundary must be explicitly approved, not guessed from a nonzero
exit status. Retain every terminal record, even if its task will be replaced.
The checked count is **acknowledged episodes**, not a claim that there were
no unlogged attempts. Do not synthesize a missing receipt from the log.

This benchmark does not authenticate the scheduler, inspect action quality,
or prove that the source trace inventory is exhaustive. It cannot upgrade
legacy runs without these records. No simulator, checkpoint or success-rate
comparison is implied by the manufactured labels.
