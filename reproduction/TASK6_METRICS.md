# Task 6: why two offline metrics ranked the same checkpoints differently

A fresh 50-update LoRA pilot saved **246 teacher-forced validation frames**
but only **six autoregressive predictions**. On the full validation set, step
50 reduced translation error. Restrict the **same teacher predictions** to the
six recorded frames, and the ranking flips. The distinction matters before
attributing a discrepancy to how OpenVLA generates actions.

This is a retrospective CPU replay of one task and two validation demonstrations.
It is independent of the 3,500-update adapter and official checkpoint benchmark.
No weights, simulator, new predictions or untracked results were used.

## Reproduce

From the repository root with Python 3.10+ and the standard library:

```bash
python3 -B -m reproduction.task6_token_controls
python3 -B -m reproduction.task6_matched_frames
python3 -B -m unittest reproduction.test_task6_token_controls reproduction.test_task6_matched_frames
```

Each command-line replay checks the input hashes, the archived verifier and
its own snapshot. Add `--json` to inspect the recomputation. The [initial
lock](TASK6_TOKEN_LOCK.md) came before scoring the breakdown. The [matched
follow-up](TASK6_MATCHED_LOCK.md) came after the initial results were known
but before computing teacher scores on the six generated frames. Neither
was blind to historical aggregate metrics.

## What improved?

The [training script](train_clean_task.py) recorded the same two validation
demonstrations at initialization and after 50 updates, without center cropping
or double quantization. The training BF16-autocast path is held fixed. For
teacher forcing, the model sees earlier expert tokens within the current
seven-component action when predicting later components. Only X, the first
token, has no such prefix.

| Validation episode | Frames | Step 0 XYZ MAE | Step 50 XYZ MAE | Always zero XYZ MAE |
|---|---:|---:|---:|---:|
| 394 | 123 | 69.58 | **31.02** | 58.40 |
| 212 | 123 | 68.20 | **21.47** | 49.67 |
| Both | 246 | 68.89 | **26.24** | 54.03 |

The unit is one decoded bin, not a metre. The zero predictor encodes raw
XYZ = (0, 0, 0) with the training quantiles. Step 50 beat both baselines in
each episode, meeting the locked criterion. X alone improved from 71.25 to
25.89 bins (zero: 64.93). Of 362 additional exact token matches, **162 were
translation**, 161 rotation and 39 gripper. Only 4 of 246 teacher-forced XYZ
triples were exact at step 50. Exact token matches and decoded-bin error
measure different things: the two uppermost digitized action intervals share a decoder centre.

As a continuity check, on the 244 rows with predecessors, repeating the
previous **expert** XYZ gave 6.45 bins of error versus 25.94 for step 50.
This uses privileged demonstration history, not an available deployment
baseline. [Scores by episode and component](results/task6_token_controls_v1.json)

## Match the frames first, then the units

The six archived autoregressive (AR) predictions are at steps 0, 61 and 122
of each demonstration. All comparisons below use the same model checkpoints.
The first three rows use decoded target bins; the last two use raw commands.

| XYZ mean absolute error ↓ | Step 0 | Step 50 | Change |
|---|---:|---:|---:|
| Teacher, 246 frames, bins | 68.89 | 26.24 | −42.65 |
| Teacher, same six frames as AR, bins | 40.17 | 41.28 | +1.11 |
| AR, six frames, bins | 38.44 | 36.39 | −2.06 |
| Teacher, six frames, raw | 0.24104 | 0.25895 | +0.01791 |
| AR, six frames, raw | 0.22111 | 0.23058 | +0.00947 |

**Frame selection:** the teacher ranking reversed in both demonstrations
without switching decoding paths. The arithmetic change in bin MAE is −42.65
on all teacher rows, +43.76 from restricting the sample and −3.17 from
switching to AR on those same six frames. X agreed between paths in all 12
frame/checkpoint pairs. This does not isolate a causal effect of teacher
forcing: the two execution paths can also differ in batching and numerics.

**Units:** the same AR outputs improve in bins but worsen in raw units.
An additional arithmetic check of the [six matched records](results/task6_matched_frames_v1.json)
shows why. Across six frames, absolute bin-error sums changed by **+158 X,
−274 Y, +79 Z**. The largest improvement was on Y, which has the smallest
raw command per bin. Applying the training bin widths (0.005915, 0.004763,
0.006840) and dividing by 18 gives **+0.009434** raw MAE against decoded
target centres. Using the original continuous targets adds +0.000037.
The [regression test](test_task6_matched_frames.py) checks this weighting.
Always predicting zero had raw MAE 0.08616 on these six frames.

**Practical consequence:** compare both decoding paths on the same frames
and report raw XYZ alongside token metrics. Six stage frames cannot stand
in for full-episode AR evaluation. This audit measures neither task success
nor the cause of a different checkpoint's failures.

## Check against continuous expert actions

One validation demonstration, **394**, also has a [tracked expert action
trace](results/expert_replay_episode394_v1.json). Its ordered 124 commands
match the original float32 action digest. Removing the terminal sample and
reapplying the training tokenizer reproduces all **861 target tokens**
(123 × 7). This establishes an action correspondence, not image identity.
The [locked check](TASK6_ACTION_LOCK.md) therefore uses these raw labels
with the archived teacher predictions rather than estimating continuous
labels from the token centres.

| Demonstration 394, teacher raw XYZ MAE ↓ | Step 0 | Step 50 | Zero | Decoded target vs raw |
|---|---:|---:|---:|---:|
| All 123 eligible frames | 0.40374 | **0.18681** | 0.34565 | 0.00351 |
| Original three stage frames | 0.19110 | 0.20764 | **0.09048** | 0.00116 |

The ranking reverses even in raw command units. Of the 123 raw targets,
6 X, 0 Y and 7 Z components fell outside the training quantile bounds.
Do not extend this raw-label result to demonstration 212 or to full-frame
generated actions. The [full AR preflight](TASK6_ACTION_LOCK.md) stopped:
the original two adapter weight files, base snapshot and TFDS source were
not present at the recorded locations.

## Do recorded joints follow the gripper sign?

All **880** task-6 pilot commands preserve the six motion components through
the simulator conversion, lie on the expected decoder grids, and have the
expected gripper polarity. Deliberately reversing the mapping matches **0**.
This is a command check. A different test compares the separation of the
recorded finger joint coordinates before and three steps after a stable
command switch. The locked test excludes short runs and missing lookahead.

| Trace | Agrees | Opposes | Flat | Excluded changes |
|---|---:|---:|---:|---:|
| Expert 185 | 2 | 0 | 0 | 0 |
| Expert 394 | 2 | 0 | 0 | 0 |
| Default 0 | 1 | 0 | 0 | 2 |
| Default 1 | 3 | 3 | 0 | 24 |
| Compatible 0 | 0 | 0 | 0 | 9 |
| Compatible 1 | 3 | 2 | 2 | 23 |

Both expert traces support the expected direction. **Policy evidence is
insufficient:** 58 of 72 switches have no eligible window and one trace
has none. A tie and a minority of agreeing events in two others also miss
the per-trace criterion. This does not establish a sign bug, contact, object
movement or the cause of the failed episodes. Expert and policy initial
states differ. [Every switch and its disposition](results/task6_action_controls_v1.json)

```bash
python3 -B -m reproduction.task6_action_controls
python3 -B -m unittest reproduction.test_task6_action_controls
```

## How much sampling is enough to rank these checkpoints?

The [sampling audit](TASK6_SAMPLING_LOCK.md) treats the two recorded teacher
trajectories as finite populations. Select **k** evenly spaced positions per
trajectory and shift the grid by one uniform random offset, independently for
each trajectory. Share those positions across checkpoints and metrics.
Every frame appears in k of the 123 possible offsets.

An offset pair passes **ranking** when step 50 beats initialization and zero
on both trajectories in bins and also in raw units for 394. The **stricter**
column additionally requires every step-50 MAE estimate to be within ±20%
of its full-trajectory value. These are exact frequencies over sample choices
on these recordings, not confidence levels or measured inference speedups.

| Design | Frames per trajectory | Correct ranking | Correct ranking and error within 20% |
|---|---:|---:|---:|
| Original first/middle/last | 3 | No | No |
| Randomly shift those same three offsets | 3 | 79.12% | 5.53% |
| Uniform triple without replacement | 3 | 89.21% | 11.96% |
| One random time per third | 3 | 91.01% | 12.48% |
| Rotated grid | 3 | 92.68% | 7.61% |
| Rotated grid | 6 | **100%** | 42.83% |
| Rotated grid | 12 | 100% | 79.12% |
| Rotated grid | 24 | 100% | **100%** |

**Ranking and error estimation need different budgets.** With six times per
trajectory, all 15,129 phase pairs preserved the ranking, but only 6,480
also met the error criterion. With 24, all met both. These are the first
passing budgets among four prespecified candidates, not mathematical minima.
Phase pairs are counted with multiplicity; different phases can yield the
same set. The [exact counts and design checks](results/task6_sampling_v1.json)
also cover each of the 302,621 uniform triples and 68,921 stratified triples
per trajectory. The two trajectories' counts combine by multiplication, not
by treating repeated frames as independent data.

```bash
python3 -B -m reproduction.task6_sampling
python3 -B -m unittest reproduction.test_task6_sampling
# Generate a schedule without loading any scores (n, budget, example offset):
python3 -B -m reproduction.task6_sampling --indices 123 6 17
```

Choose a uniform offset from 0 through n−1 **before** reading any losses,
record it, and reuse the schedule for each checkpoint on that episode.
The positional sampler is reusable; the empirical budgets require independent
validation on new tasks, trajectories and real generated actions.

## Stress test: the endpoint result does not transfer to close comparisons

The [follow-up](TASK6_TRANSFER_LOCK.md) froze both candidate budgets, then
tested **every adjacent checkpoint pair** on the same trajectories. Each
sample had to preserve the direction of the full-episode difference between
steps and the direction of the newer checkpoint's difference from zero.
The same frame indices were used for all comparisons within one episode.

| Correct comparisons over 15,129 phase pairs | 6 frames per trajectory | 24 frames per trajectory |
|---|---:|---:|
| 0→50 and zero (original control) | 100% | 100% |
| 0→10 and zero | 25.28% | 51.22% |
| 10→25 and zero | 47.11% | 97.56% |
| 25→50 and zero | 100% | 100% |
| All adjacent, without zero | 40.69% | 95.12% |
| **All adjacent, including zero** | **10.71%** | **51.22%** |

**Neither budget passed the locked 95% transfer threshold.** A close
comparison matters here. On demonstration 394 the raw XYZ MAE at step 10
was 0.35151 compared with 0.34565 for zero. With 24 sampled frames, only
63 of 123 phases on that demonstration preserved the 0→10 and zero
comparisons together across both units. The full-episode teacher audit
should take precedence over a sparse checkpoint leaderboard.

[Full scores and counts](results/task6_sampling_transfer_v1.json) ·
[Source](task6_sampling_transfer.py)

```bash
python3 -B -m reproduction.task6_sampling_transfer
python3 -B -m unittest reproduction.test_task6_sampling_transfer
```

**Alternative:** [certify the ranking or keep scoring](TASK6_CERTIFICATES.md).
This exact interval replay checks all 21 comparisons without assuming that
a fixed frame budget will preserve them.
