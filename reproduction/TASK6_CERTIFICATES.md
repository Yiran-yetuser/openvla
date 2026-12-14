# Certify the ranking or keep scoring

A six-frame sample often missed [adjacent checkpoint rankings](TASK6_METRICS.md#stress-test-the-endpoint-result-does-not-transfer-to-close-comparisons).
Instead of forcing a decision from a sample, ask whether **any** legal
completion of the unseen predictions could still change the answer.

The [locked replay](TASK6_CERTIFICATE_LOCK.md) checked 21 comparisons from
four archived teacher checkpoints. In the target-first order, the scorer
requested 463 of the original 492 two-frame batches. **All 21 signs matched
the full scores.** The 29 unrequested batches are 5.89% of the reference
query count. This is an offline calculation, **not measured GPU savings**.
The archive already exists, and alternating checkpoints can cost more time
than it saves. Chronological order requested 465 batches, so sorting accounts
for just two of the 29.

| Query order | Step 0 | Step 10 | Step 25 | Step 50 | Total |
|---|---:|---:|---:|---:|---:|
| Dense reference | 123 | 123 | 123 | 123 | 492 |
| Chronological + bounds | 118 | 117 | 116 | 114 | 465 |
| Target-first + bounds | 117 | 118 | 116 | 112 | 463 |

## Why the decision holds

For a target bin y ∈ [0,254], an unknown prediction contributes between 0
and max(y, 254−y) absolute error. In raw command units, the minimum is the
distance from the continuous label to the nearest legal bin centre, and the
maximum is the distance to the farther endpoint. Sum the three coordinates
and all rows separately for each checkpoint, demonstration and unit.

For every observed prediction, replace that row's interval by its actual
loss. This can only shrink the remaining range. Checkpoint B is guaranteed
better than A if B's **upper** total loss is strictly below A's **lower**
total loss. Overlap, including a shared endpoint, is unresolved. Equal
singleton intervals certify a tie. Once all comparisons involving a step
are resolved for the trajectories in a batch, skip that query. Every other
batch is revealed in full, including the one spanning both demonstrations.

The [proof record](results/task6_certificates_v1.json) stores exact integer
endpoints. Divide by the corresponding MAE denominator to obtain an error
interval. Use arbitrary-precision integers for the raw-unit entries.
A rank guarantee does not recover the exact score.

## Check it

```bash
python3 -B -m reproduction.task6_certificates
python3 -B -m unittest reproduction.test_task6_certificates
```

The [tests](test_task6_certificates.py) substitute hostile endpoint values
for skipped predictions, force exact ties that need the full evaluation,
and reject malformed batches. The independent dense scorer is evaluated
after the two query schedules. The result applies to the archived batch
outputs, not to new generations, changed batching or live robot behavior.

## One visit per checkpoint: do not deploy on these results

The [prespecified single-visit replay](TASK6_SINGLE_VISIT_LOCK.md) allowed
only one contiguous pass through each checkpoint. The fixed order 0,25,10,50
used **469/492 queries**: 23 fewer (4.67%), below the 25-batch gate. The
natural 0,10,25,50 order used 476 in the same target-first batch order.
All 48 schedules preserved all 21 comparisons, but their costs ranged from
452 to 485 queries. A retrospectively cheaper order does not change the
failed primary decision. Keep the dense evaluator as the default.

Why does order matter? While a neighboring checkpoint is unvisited, its
entire loss range is still possible. The current checkpoint's narrower
range lies inside it, so a strict comparison cannot yet be certified.
At most two checkpoints in this four-node comparison cycle can have both
neighbors visited earlier. The [complete record](results/task6_single_visit_v1.json)
contains every permutation in both batch orders. These are query counts,
not GPU latency or memory measurements.

```bash
python3 -B -m reproduction.task6_certificates --single-visit
```
