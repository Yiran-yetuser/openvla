# Sampling stress test: closer training checkpoints

Starting at `77fdbc0`. The previous phase showed perfect ranking for the
two most separated archived checkpoints at six samples per episode. That
result is conditional on this comparison. These trajectories and overall
historical token accuracies are already known. This is a retrospective
stress test, not new data or independent external validation.

- Freeze the [original inputs, units and alignment](TASK6_SAMPLING_LOCK.md).
  Both 123-row validation trajectories, decoded XYZ bins, plus verified raw
  XYZ labels on 394 only. Require exact agreement of all keys, hashes and
  targets at steps 0, 10, 25 and 50. Use the training path throughout.
- Before computing the intermediate XYZ scores, fix **all adjacent pairs**:
  (0,10), (10,25), (25,50). Do not pick the best checkpoint. For each pair
  and available trajectory/unit, determine the signs of (new minus previous)
  and (new minus zero) from the full population. Preserve the exact signs,
  including ties, on the sample. A reversal or new tie is a miss.
- Use all 123 circular grid phases per trajectory at the **frozen** budgets
  6 and 24. Reuse the same phase for every checkpoint and metric within a
  trajectory, independent across trajectories. Report all-frame scores,
  per-pair hits and joint frequencies over all 15,129 phase pairs, maintaining
  phase multiplicity. Recompute the known (0,50) reference as a control.
- Primary: does k=6 preserve every adjacent comparison and its zero contrast
  on **the same sample** in at least 95% of phase pairs? Secondary: does
  k=24? Also report the adjacent comparisons without the zero contrast to
  distinguish near-tied checkpoints from a close baseline. No new budgets or
  attempts to optimize the offsets. No inference about AR or policy success.
