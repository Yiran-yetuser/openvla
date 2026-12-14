# Single-residency stress test for the ranking certificates

Starting at `a9bdbb2`, the 463- and 465-query interleaved counts are known.
They ignore checkpoint switching. No model is loaded in this follow-up.
Keep every [bound, batch, comparison and gate](TASK6_CERTIFICATE_LOCK.md)
unchanged except the order of requesting checkpoint/batch pairs.

- **One contiguous visit per checkpoint**, no reloads or interleaving.
  The primary order is **0, 25, 10, 50**, with the existing target-first
  batch order inside a visit. The four model comparisons form a cycle
  0–10–25–50–0. Placing 0 and 25 first makes both remaining checkpoints
  eligible to stop early. This graph criterion fixes the order before
  measuring any single-residency batch counts.
- Enumerate all 24 checkpoint permutations in both target-first and
  chronological batch order for sensitivity, including the natural
  0,10,25,50 order. Record every count, query-order digest and exact
  agreement against the independently computed dense directions. Do
  not choose a replacement winner after scoring.
- For this comparison rule, a checkpoint with a neighbor still unvisited
  has to reveal all of its batches. Its entire possible total-loss interval
  lies in the untouched neighbor's initial interval, which is not a
  singleton. They cannot yet be strictly separated or tied exactly.
  Verify that any checkpoint skipping a batch has both neighbors earlier,
  and that at most two checkpoints can skip queries in a permutation.
- The primary must preserve all 21 exact directions and skip at least
  25 of 492 batches. A miss is a **no-go** for promoting this scorer under
  the one-visit constraint. No order tuning, thresholds, new samples
  or claims of GPU/runtime savings. The order sensitivity result concerns
  just these 48 frozen simulations, not all possible scoring algorithms.
