# Necessary conditions for short generation: archived negative control

At `707ec1b` the three synthetic collisions, the provenance of the four
task-6 pilot traces and their successful numerical contract checks are
known. This follow-up fixes the following diagnostic before counting
candidate rows. Do not generate, impute, or certify historical token IDs.

**Conditional hypothesis.** Assume the exact recorded decoder arithmetic:
a single unpadded prompt ending in ID 29871 followed by k fresh tokens,
1 ≤ k ≤ 6, with EOS (<31744) as the final fresh token. The returned sequence
includes the prompt; there is no padding after EOS or truncation of the
prompt. The seven-position slice then contains 29871 at zero-based position
6−k and EOS at position 6. Both must decode to index **254**. Consequently
a necessary condition for this particular early-stop mechanism is a top
gripper bin and a top bin on at least one of the six motion components.
Use the union, not a sum across k. A full seven-token EOS would require the
top gripper only and is a different event. More generally, a selected ID
outside [31744,31999] maps only to a boundary bin (0 or 254).

- Use all four hash-bound [task-6 traces](TASK6_ACTION_LOCK.md) and the
  original training statistics. Check numerical contract and exact
  (within 1e−10) grid membership for all 880 pre-conversion commands.
  No exclusions. No older task-0 histories or full-suite outcomes.
- Report per trace: number satisfying the short-stop necessary condition,
  the count for each k, the top-gripper count, and number with any boundary
  coordinate in all seven and in the six motion axes alone. Report the same
  conditions separately for the first command in each trace. Aggregate
  command counts are descriptive, never independent trials.
- Verify the necessary condition on synthetic examples for every short k,
  including a control where a legal action mimics the same bins. Confirm
  that a full-length EOS can evade the short-stop condition. Every valid bin
  has a legal preimage; no positive lower bound on the event follows.
- Treat matches only as **not excluded**, never detections or estimates.
  The result is a logical upper bound conditional on the stated sequence
  format and decoder. Failure of the source, calibration or numerical checks
  is a technical stop. No image, model, simulator or GPU access.
