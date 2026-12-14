# Locked replay: certify or continue instead of trusting a sparse ranking

At `40410b0` the full teacher scores, sampled reversals and comparison
directions are known. The purpose is to test an evaluator rule, **not** to
rediscover those directions or claim an independent model result. The cost
counts below have not been calculated. All inputs remain pinned by the
[adjacent comparison](TASK6_TRANSFER_LOCK.md) and its underlying checks.

## Contract

- Score all adjacent steps (0→10, 10→25, 25→50), the endpoint 0→50 and
  10, 25, 50 versus zero on the same 123+123 fixed teacher frames.
  Each comparison is separate in 394 bins, 394 raw, and 212 bins:
  **21 signed comparisons** including ties. No AR or simulator endpoints.
- Replay the original validation batching: (394,t=0..122) then (212,t=0..122),
  two consecutive rows per original batch, preserving the mixed boundary
  batch. Four checkpoints × 123 batches = **492 batch queries** in the
  dense reference. A requested batch always costs one even if only one of
  its rows is still needed. No regrouping, single-row discounts or free
  predictions. The archive was already generated and loaded. A query means
  revealing a fixed batch's XYZ predictions to a scoring algorithm, **not**
  avoided inference, I/O or wall-clock time.
- The algorithm sees target labels, known zero-baseline loss and action
  decoder geometry, not the reported scores or future prediction errors.
  Unrevealed decoded coordinates range from bin 0 to 254 inclusive.
  Use exact per-coordinate minimum and maximum attainable absolute loss
  against each target, summed over XYZ and rows. Use rational or common-
  denominator integer arithmetic. Revealing a prediction replaces its
  range by the exact loss. Certify a strict direction only if the possible
  total-loss intervals are strictly disjoint; certify a tie only when both
  intervals are singletons at the same value. Touching intervals are not
  a strict ranking.
- At each batch visit checkpoints in 0,10,25,50 order. Query only if an
  unresolved comparison involving that checkpoint exists for a metric of
  a trajectory in this batch. Resolve comparisons after each query; once
  certified, no reversal is possible. Exhaustion without all 21 signs or
  any disagreement with independent full scores is a technical stop.
- **Primary order**: descending sum of target-derived upper bounds on XYZ
  bin loss across the two batch rows, ties by original ordinal. **Control**:
  original chronological batch order. Compare both to the dense baseline,
  do not promote the control instead of the primary after observing cost.
  Report per-checkpoint calls, total and skipped batch counts, all signs,
  worst-case intervals at the stopping point and a query-order digest.
- Engineering criterion fixed before cost replay: the primary must match
  every dense sign and skip at least 5% (at least 25/492) of batch queries.
  If it does not, retain the dense reference. No order or threshold tuning.
  Check the proof rule on synthetic ties, overlapping intervals and
  oppositely completed unseen predictions. This replay assumes predictions
  of a fixed original batch do not depend on call order. No assertion of
  that property on the actual GPU is made or needed for this offline audit.
