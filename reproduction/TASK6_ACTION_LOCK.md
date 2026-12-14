# Task 6: frozen full-frame AR protocol and CPU fallback

This **retrospective** continuation starts at `bf92ebe`. The earlier six-frame
AR comparison, aggregate teacher scores and historical replay outcomes are
known. No new full-frame AR outputs exist. The two CPU checks below are fixed
before computing their outcomes. No new trajectories, downloads or training.

## Full-frame generated actions: blocked, no launch authorization

On the original machine the archived manifests, adapter configs, statistics
and evaluation JSONs for steps 0 and 50 still match, but **both adapter weight
files, the pinned OXE snapshot directory and the TFDS root are missing** at
their recorded locations. No substitute checkpoint, synthetic action, resized
simulator screenshot or different demonstration is admissible. Recreating
step 0 from a different loader is not permitted. Optimizer state is missing
too; it is not an input to frozen evaluation.

If the authorized exact artifacts become available:

1. Require matching hashes for all 12 base files in the split manifest and
   both adapter weights/configurations/statistics in the step manifests. The
   base is OXE `47a0ec7fc4ec123775a391911046cf33cf9ed83f`. Adapter SHA-256:
   step 0 `8d6827dcaa538455015eeb3e7809aba051e2de865b242e903854f69704f10237`,
   step 50 `d419ec119bfac0dacc301d55950d0c97bd1a6f84e9ae6cf336c5fb35c1a04c54`.
   No optimizer or executable checkpoint payloads. Verify processor, code,
   dependencies, offline-only access and model origins before any import.
2. Reconstruct episodes 394 and 212 only by the original unshuffled TFDS
   full-stream order for `libero_spatial_no_noops`, not a sliced stream.
   Match both episode fingerprints and the 246 exact (episode, timestep,
   resized-image SHA-256, instruction, target tokens) keys against the original
   training-loader evaluations. Match full seven-component labels to the pinned
   training quantiles/normalization. Skip terminal rows; t=0..122 per episode.
   Use the original TF decode and dlimp resize to 224 by 224 without cropping
   or augmentation. No model calls on a mismatch.
3. Require a new exclusive GPU admission from the project coordinator,
   no active compute job, adequate free host RAM, at least 10 GiB free VRAM,
   2 GiB free disk, enforced timeout and full process-tree cleanup. Never
   preempt another job. No network, no generation outside the assigned slot.
   One model at a time, seed 7, NF4/BF16, double quantization off, SDPA,
   original k-bit training preparation before adapter load, eval mode,
   inference mode, BF16 autocast and greedy single-image `get_vla_action`.
4. At most 492 generation calls: 246 rows × two steps. First verify the
   existing six fixed AR commands at each checkpoint exactly, counting
   those calls toward 492; no scoring before both anchors and all rows pass.
   Stop on mismatch, duplicate, nonfinite, out-of-grid action, runtime error,
   changed hash, incomplete coverage or loss of admission. Do not retry,
   publish a partial comparison or tune checkpoints. No GPU slot was booked.
5. Primary: step 50 must **strictly** improve absolute raw XYZ command MAE
   versus **both** step 0 and raw XYZ zero in **each** trajectory. Secondary:
   same paired decoded bins, per-axis errors, gripper after sign conversion,
   and full-frame vs six-frame ranking. No closure or success inference.

An old, different diagnostic timed 72 AR calls plus 24 teacher passes and
data processing in 42.18 s, excluding model load. Linear scaling by AR count
suggests about 4.8 minutes as an order-of-magnitude reference, not a measured
runtime or guarantee. Reserve up to 15 minutes only with separate approval
and a qualified supervisor. A 60-second slot is unsuitable.

## Available CPU controls: no GPU or dataset required

Use the tracked inputs from [the teacher control](TASK6_TOKEN_LOCK.md) and the
following tracked reports under `reproduction/results/`, including their
hash-bound child traces:

- `expert_correspondence_v1.json`: `f0f2a852e0f1fb11e7bade60e6366f525cbe23b21e851727874911a74f8b0272`
- `expert_replay_v1.json`: `b6e0471cb57f7dd547592629020e859907cb941d94e3da0309d799e98bc5924a`
- `clean_task_closed_loop_v1.json`: `02e978ab2fec3feaeaf07d5e7d1e8ef7b1421441f149f8e11bb84eba83473ea2`

**A. Continuous label cross-check.** Only demonstration 394 has both a
validation teacher archive and a full exact expert action correspondence.
Check the matching demo name, episode fingerprint, simulator initial-state
digest, ordered original indices and SHA-256 of every little-endian float32
action. Match all 123 eligible expert commands to teacher targets after
training normalization/tokenization and the three stored raw AR targets;
exclude the terminal row. Stop on any mismatch. No image identity claim.
Decode step 0 and 50 XYZ predictions using the training quantiles, compare
raw XYZ MAE against those expert labels on all 123 rows and separately on
the original three stages. Require step 50 to beat initialization and zero
on all 123 rows for a primary pass. Also report decoded-label error against
raw commands and clipping counts. No extrapolation to episode 212.

**B. Command convention vs measured response.** Check all four recorded
task-6 pilot traces (two loader paths × two initial states, 220 rows each).
For every row, require all six decoded motion components to be on the training
grid (absolute tolerance 1e-10) and identical after conversion. Check the
unscaled gripper grid and require simulator sign = −sign(2 × policy − 1);
reject ties. Include a deliberately reversed-sign negative control.

Do observed finger joints move accordingly? Use the two successful expert
traces (185, 394) as separate positive controls, not paired initial states.
For every command reversal at t with three consecutive old samples before t,
three consecutive new samples from t and a recorded position at t+3, take
gap = abs(qpos[0] − qpos[1]) from the **pre-action** observations. A response
agrees when −simulator_sign × (gap[t+3] − gap[t]) > 0.001 in recorded joint
units, disagrees below −0.001 and is flat otherwise. Count all changes and
excluded windows. Do not infer contact or measured object displacement.
Require at least one eligible agreement in each direction in **each** expert
trace with no opposing eligible response, then at least one eligible event
and a strict majority agreeing in **each** policy trace; otherwise return
insufficient or failed support. Never pool away an empty or failing trace.
No lag search, frame substitutions or data-dependent cutoffs.
