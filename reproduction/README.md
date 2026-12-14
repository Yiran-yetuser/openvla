# OpenVLA on LIBERO-Spatial: when a lower error hides a stalled robot

A local OpenVLA-7B QLoRA adapter beat an always-zero translation predictor by **37.9% in mean absolute error** on 24 training frames. It beat zero on just **10 of the 24 frames**. A single, nearly zero XYZ command accounted for 16 predictions, then reappeared in 439 of 440 commands across two separate task-0 simulator traces.

This is a diagnosis of a failed reproduction, not a new model. The **413/500** full-suite result belongs to the **official fine-tuned checkpoint**. The local adapter scored **5/500**.

A [separate task-6 audit](TASK6_METRICS.md) shows why checkpoint rankings can reverse when a 246-frame teacher-forced evaluation is reduced to six stage frames, even **before** switching to autoregressive decoding.

## One-command CPU verification

From the checkout root, Python 3.10+ only. No installation, model, network,
simulator or GPU is needed. This command does not write experiment outputs.

```sh
python3 -B -S -m reproduction.verify_cpu
```

The [release inventory](cpu_release_v1.json) pins 70 specific Git inputs at
`167ac02`: code, tests, tracked records and expected results. The verifier
checks their bytes before running 120 tests in four phases, then independently
replays the [manufactured resume challenge](RESUME_CHALLENGE.md) against its
pre-score seed commitment. It also exercises [same-call token capture](TOKEN_CAPTURE.md)
with CPU stand-ins. The task-6 single-visit cost gate **failed**; successful
verification reproduces that negative result, not a speedup.

Missing or changed required files, skipped tests and mismatched results stop
the command. It does not search for replacement files. Historical suite scores
come from tracked audits, not raw-log reconstruction. To additionally require
the two original **official** logs, append `--official-logs DIR`. Either missing
or altered log fails the run. Original adapter process logs are not certified
by this command. The reported Git chain documents file history, not individual
authorship or a signed attestation.

## Recalculate it

From the repository root, use Python 3.10+ and the standard library. No model, dataset, GPU, simulator or network is needed.

```bash
python3 -B -m reproduction.replay_libero_evidence
python3 -B -m unittest reproduction.test_replay_libero_evidence reproduction.test_libero_eval_results
```

The first command recomputes the diagnostics and checks the [snapshot and SHA-256 fingerprints](results/libero_replay_v1.json) of 11 tracked inputs. Add `--json` to print a new calculation without comparing the snapshot. The second runs 24 tests, including a 500-row ledger with one overlap and one omission.

The tracked files contain **per-frame predictions and four action traces**, but only **audits and provenance** for the full suites. The default command therefore checks full-suite accounting, not individual outcomes from the underlying logs. If you also have the two original completed official logs, run:

```bash
python3 -B -m reproduction.replay_libero_evidence --official-logs experiments/logs
```

This additionally checks both log digests, reparses 500 control trials and 10 pilot trials, pairs the state-0 outcomes and verifies the loader source hash. It does not read the interrupted adapter logs or rerun inference.

## 1. What did the average miss?

The [local](results/full3500_diagnostic_v1.json) and [official](results/official_diagnostic_v1.json) records cover the same eight training demonstrations, four instructions and three timepoints per demonstration: start, midpoint and penultimate step. [The replay](motion_evidence.py) joins by episode and timestep, then requires the resized-image hash, instruction, episode length and raw seven-component target to match. Both diagnostics used NF4 with BF16 compute and double quantization off.

For each frame, take the mean absolute difference between the **first three** decoded command components and the corresponding raw demonstration target. Average those errors across frames. The zero predictor always returns `(0, 0, 0)`; it is an offline baseline, not a simulated controller. No rotation or gripper term enters this metric.

| Prediction, center crop | XYZ MAE ↓ | Frames beating zero | Distinct XYZ | Near-zero commands |
|---|---:|---:|---:|---:|
| Always zero | 0.21603 | 0/24 | 1 | 24/24 |
| Base, adapter disabled | 0.34376 | 7/24 | 24 | 0/24 |
| Local adapter | 0.13421 | 10/24 | 9 | 16/24 |
| Official checkpoint | 0.01892 | 23/24 | 24 | 0/24 |

The adapter's most frequent XYZ vector had norm **0.00424**. The 16 occurrences span all eight demonstrations and correspond to 16 different target translations. The smallest target norm among all 24 frames was 0.04235. The repeated output appeared at 7/8 starts, 3/8 midpoints and 6/8 penultimate steps. Without center cropping, 12 of the same 16 frames still produced that exact vector.

| Group chosen by the adapter output | Frames | Adapter XYZ MAE | Zero XYZ MAE | Adapter wins |
|---|---:|---:|---:|---:|
| Repeated vector | 16 | 0.12780 | 0.12640 | 2/16 |
| Other vectors | 8 | 0.14704 | 0.39531 | 8/8 |

The mean improved because the eight other predictions helped substantially on larger target motions. On the 16 repeated predictions, mean error was slightly worse than zero. This split is descriptive and post hoc. These are training frames, not 24 independent evaluation episodes.

## 2. Does that exact vector recur in simulation?

The replay obtains the vector **only from the training-frame record**, then looks for it in [two adapter traces](results/sim_local_full3500/) and checks the same two initial-state indices in [official traces](results/sim_official/). These are separate task-0 diagnostics with center crop, seed 7 and double quantization off. The task-0 instruction does not appear in the eight sampled training demonstrations. Initial recorded end-effector positions and gripper joint positions match within each pair; the legacy traces do not contain full simulator-state or first-image hashes.

| Initial state | Checkpoint | Success | Exact adapter XYZ | Near-zero XYZ | Longest near-zero streak | Maximum sampled excursion |
|---|---|---|---:|---:|---:|---:|
| 0 | Local | No | 220/220 | 220/220 | 220 | 2.94 mm |
| 0 | Official | Yes | n/a | 3/80 | 3 | 383.40 mm |
| 1 | Local | No | 219/220 | 219/220 | 189 | 3.65 mm |
| 1 | Official | No | n/a | 195/220 | 50 | 15.01 mm |

Exact equality is checked for XYZ only, within the same adapter. The official checkpoint has slightly different denormalization statistics. For cross-checkpoint comparisons, “near zero” means command norm below 0.02, the [existing diagnostic threshold](analyze_action_traces.py). Millimetres come from maximum Euclidean distance to the first recorded end-effector position, using pre-action observations. A command is not a measured displacement.

The official failure on state 1 matters: stalling was **not unique to the local adapter**. These four traces cannot identify the cause of the full-suite gap. In particular, the 440 local commands belong to only two episodes.

## 3. Keep the benchmark and the diagnosis separate

| LIBERO-Spatial, seed 7 | Inference | Scored result | Source |
|---|---|---:|---|
| Official fine-tuned OpenVLA-7B | NF4/BF16, double quantization off | 413/500 (82.6%) | [Control audit](results/official_full_eval_audit_v1.json) |
| Local rank-32 QLoRA, 432 demonstrations, 3,500 updates | NF4/BF16, double quantization on | 5/500 (1.0%) | [Segmented ledger](results/full_eval_merged_audit_v1.json) |

The local run executed 382 + 125 + 25 = **532** rollouts. The complete replacement for task 7 superseded all 32 trials in its old partial segment, regardless of outcome. Task 9 used disjoint ranges `[0,25)` and `[25,50)`. The [ledger replay](replay_libero_evidence.py) checks each declared (task, state) slot has exactly one owner. A count of 500 alone would miss an overlap offset by a gap.

The two suite results differ in training recipe, checkpoint and inference settings. Local training used double quantization off, unlike local suite evaluation. The earlier adapter launch did not log its weight digest; [provenance](results/full_eval_provenance_v1.json) also records changes between evaluator versions. A separate [official checkpoint pilot](results/official_dq_pair_audit_v1.json) paired state 0 on each task: eight joint successes and two joint failures, no flips. It reused the first state of each task from the control and added just 10 trials. It neither establishes equivalence nor explains the adapter result.

## Engineering scope

- [Evaluator](../experiments/robot/libero/run_libero_eval.py): explicit task selection, state offsets, serialized configuration, failure handling and optional action traces. An [opt-in action contract](LIBERO_ACTION_CONTRACT.md) checks the training statistics and decoded motion/gripper conventions before a policy command reaches the simulator.
- [Loader](../experiments/robot/openvla_utils.py): explicit quantization path and adapter loading. [Action metrics](action_metrics.py) distinguish simulator gripper conventions from training targets.
- [Original segmented merge](merge_libero_eval_runs.py) and [offline replay](replay_libero_evidence.py): separate repeated execution from valid coverage, then connect diagnostics to observed motion without loading model weights.

These are changes around [upstream OpenVLA](https://github.com/openvla/openvla). The results do not show a new policy, speedup, causal quantization effect or reproduction of a multi-seed paper average.
