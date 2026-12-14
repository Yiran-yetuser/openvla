# Locked sampling audit: can a six-frame checkpoint comparison be less brittle?

Starting point `5b1fdde`. This is a retrospective **evaluation-design** audit.
The failures of the legacy first/middle/last rule on both validation trajectories,
the all-frame teacher rankings, and the presence of exact continuous labels only
for demonstration 394 are already known. The comparison below fixes the candidate
design, budgets and acceptance thresholds before enumerating its outcomes. It is
not validation on fresh trajectories, an AR estimate, or a new policy benchmark.

## Population and estimands

Use only the [pinned teacher archives](TASK6_TOKEN_LOCK.md) and the
[float32-verified action labels](TASK6_ACTION_LOCK.md). Steps 0 and 50 and
raw zero are the sole arms. Keep the same decoded-bin absolute XYZ errors for
all 123 rows of each of episodes 394 and 212. Additionally require raw command
MAE ordering on the 123 exact continuous labels of 394. Use the known strict
full-episode comparisons: step 50 must beat *both* step 0 and zero, separately
in every eligible episode and unit. Ties count as misses.

## Design fixed before enumeration

For k in **3, 6, 12, 24** samples per episode, use a uniformly rotated grid:
choose phase r uniformly from 0..122 independently per episode, then select
`(r + floor(j*123/k)) mod 123` for j=0..k−1, sort chronologically. Apply the
same indices to both model checkpoints and all metrics within an episode.
This is circular *sampling* only; no simulator state is carried across the
boundary. Every timepoint occurs in exactly k of the 123 phase draws. Count
all 123 phases with multiplicity, even if some yield the same set. Enumerate
exactly; no Monte Carlo, luckiest phase or seed selection.

Controls: original fixed times 0,61,122; all rotations of those original
offsets; uniform sampling of 3 distinct timepoints without replacement
(all C(123,3) unordered triples); one uniformly chosen sample in each of the
three consecutive 41-frame intervals (all 41³ triples); and the full census.
These controls cannot replace a failed candidate. Use independent draws across
the two trajectories, so exact joint rates are products of per-episode rates.
Within 394, raw and bin metrics must pass on the **same** draw.

## Gates and interpretation

1. Report the smallest predeclared rotated-grid budget with **at least 95%**
   joint correct ranking across both episodes and both available units.
2. Separately report the smallest budget with **at least 95%** joint success
   for correct ranking **and** step-50 XYZ MAE within ±20% of the known
   full-episode value for every available episode/unit. No numerical-accuracy
   claim from a ranking-only pass. Use integer ratios for the probability gate.
3. Report all controls and budgets, exact numerators/denominators, per-episode
   failure counts and mean estimation bias. Verify equal timepoint coverage
   and zero mean bias (absolute tolerance 1e−10) for each randomized design.
   A failure of any implementation invariant is a technical stop. Do not add
   budgets or loosen cutoffs after scoring.

The 95% is an exact frequency over sampling designs on two fixed demonstrations.
It is **not** a confidence level, population guarantee, or proof for generated
actions, other tasks, seeds or checkpoints. No new data, launch or change to
the historical evaluator. Reusable code must accept an explicit phase, not
select frames based on observed losses.
