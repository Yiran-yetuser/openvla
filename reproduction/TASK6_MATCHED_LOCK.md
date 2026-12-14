# Follow-up lock: distinguish frame selection from the decoding path

This is a **post-hoc follow-up** to [the locked task-6 control](TASK6_TOKEN_LOCK.md).
The aggregate teacher XYZ-bin decrease (68.89 to 26.24) and six-frame autoregressive
raw XYZ increase (0.22111 to 0.23058) are known. They cannot be compared directly:
the sample, conditioning path and units differ. Before computing the matched-frame
breakdown, fix the following controls.

- Same three SHA-256-pinned inputs, same training BF16 path, same step 0 and 50,
  same two validation demonstrations, no selection or tuning. No other inference,
  weight or data access. Reuse all first-pass validation checks.
- For each of the six recorded frames (episodes 394 and 212, t=0,61,122), decode
  the teacher prediction, and reconstruct autoregressive (AR) bin indices from the
  stored action via the training-only quantiles. Stop on any XYZ reconstruction
  error above 1e-10 raw units. No claim to recover a unique token ID: two IDs
  share the highest bin. Score against the same target bins in both paths.
- Let delta mean step 50 minus step 0 mean absolute XYZ error in decoded bins.
  Report A = all 246 teacher delta; F = six-frame teacher delta minus A;
  P = six-frame AR delta minus six-frame teacher delta. Verify A+F+P equals
  six-frame AR delta before rounding. Positive means worse. A sign reversal
  already occurs on the matched teacher subset only if A < 0 and A+F > 0;
  a reversal from matched teacher to AR only if A+F < 0 and A+F+P > 0.
  No other frames or thresholds. Show per-episode outcomes as well.
- On the six matched frames also score both paths against raw XYZ in command
  units, using bin centres for the teacher. Count X (first token) disagreements
  in decoded bins and show per-frame absolute bin errors for both paths. Report
  every row. X does not have earlier action tokens; any X mismatch invalidates a
  pure earlier-token explanation. Even X agreement does not isolate earlier-token
  substitution: teacher and generation calls can differ in batch, cache and
  numerics, among other factors.

This is an accounting identity on archived outputs, not a causal decomposition or
a test of policy success. Do not extrapolate the six-frame comparison to 246 AR
frames or to a different adapter.
