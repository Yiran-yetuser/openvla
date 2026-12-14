# LIBERO CLI: strict action-boundary acceptance plan

Baseline `5c2054b`. This work is independent of the single-visit cost
decision, which remains **no-go**. Existing tests check offline gripper and
normalization examples. The actual rollout CLI checks key presence by assertion;
the policy helper checks shape by assertion. The HF decoder defaults a missing
mask to all seven axes, whereas the offline metrics helper assumes six scaled
axes and an unscaled gripper. Therefore a historical metric check alone cannot
qualify the deployment boundary.

Add an opt-in expected SHA-256 of an explicit LIBERO action contract. Require
the selected suite/key, seven finite q01/q99 entries, strict Boolean six-on,
gripper-off mask, positive motion spans, gripper reference endpoints 0 and 1,
and the exact 255-centre decoder grid. Bind the wrapper statistics and the
decoder actually serving predict_action. Pin action order, quantile semantics
and the open/close convention. Reject disagreement before environment creation.
No unpinned-stat fallback in strict mode. Do not rewrite historical evidence.

Before each policy action reaches the simulator, check flat finite numeric
length seven, the six calibrated grids, an unscaled decoder-centre gripper
inside [0,1] and the expected signed output with all six motion values
unchanged. Allow 1e-10 absolute round-off on the decoded grid/endpoints.
Reject ambiguous 0.5 and fail closed on errors even with optimizations or
fail_fast disabled. Preserve the default path for historical compatibility.
The pin is a statement about the action interface, not a weight checksum,
a signature from a third party or a guarantee of valid generated token IDs.

Acceptance: CPU-only tests for malformed metadata, wrapper/decoder mismatch,
off-grid values, wrong dimensions, nonfinite inputs, ambiguous/incorrect
gripper sign, pre-step rejection and both polarities. Test the actual
evaluator loop and robot conversion routines with minimal substitutes for
unavailable dependencies, with Python normally and under -O. Cross-check
all 880 archived pilot commands in the exact recorded order and report any
rejections without changing bounds. Do not claim a run of Draccus, GPU,
weights or a live simulator unless actually executed. No downloads.

## Usage and verification

For a **trusted** training `dataset_statistics.json` file containing the
dataset-keyed statistics, run from the repository root:

```bash
python3 -B -m experiments.robot.libero.action_contract /path/to/dataset_statistics.json --suite libero_spatial
```

Save the 64-character digest with the training record. Optionally pass
`--expect <saved-digest>` to check a local copy. Add
`--expected_action_contract_sha256 <saved-digest>` to the usual
`experiments/robot/libero/run_libero_eval.py` command. Never derive a new
pin from an unverified runtime when the check reports a disagreement.
Do not pin another suite or checkpoint using this task-6 example.

The digest covers the selected key, action order, q01/q99 values, mask,
decoder convention and gripper direction. Model weights, prompts, images,
and other training settings require separate provenance checks. The strict
mode compares loaded wrapper and bound decoder statistics **at startup** and
checks every generated action before execution. It cannot detect a malformed
generated token that has already been clipped to a valid output centre.
Strict runs stop on evaluation exceptions even without `--fail_fast`.
Logs and optional action traces retain the pin; unpinned logs keep their
historical configuration shape.

For the fresh task-6 pilot, the [training split](results/clean_task_split_audit_v1.json)
and the surviving checkpoint statistics indicated the same action interface:
`badcb7bf0b4ca5376543a313a460b2ebea4a47dfc7de8c36b44fb1d71c28bf0a`.
All 880 archived policy/simulator pairs passed. This is a **retrospective**
check, not an assertion that the old runs used the new strict mode.

```bash
python3 -B -m unittest reproduction.test_libero_action_contract
python3 -B -O -m unittest reproduction.test_libero_action_contract
```

The [tests](test_libero_action_contract.py) exercise the actual evaluation
loop and in-place gripper conversion with CPU substitutes for the model,
array library, CLI decorator and simulator. They check the action trace,
an unchanged legacy configuration, and errors before a policy action can
be executed or scored. The original OpenVLA Python environment was not
available; real Draccus option parsing, model loading and simulation were
not executed. The standalone digest CLI was tested directly.

## A valid seven-vector is not proof of seven generated action tokens

The [recorded HF implementation](../prismatic/extern/hf/modeling_prismatic.py)
asks for at most seven tokens, takes the last seven IDs of the returned
sequence, and clips the resulting decoder indices. Its source hash matches
the task-6 base manifest. **The archived model calls did not save the original
generated IDs. They cannot be certified by this check.** No inference about
historical failure frequency follows from the synthetic examples.

For a prepared prompt `[1,101,102,103,104,105,29871]`, assume the generator
returns the prompt followed by one of the continuations below. Here 2 is a
**synthetic** EOS ID. The decoder has 256 action IDs, 31744 through 31999,
but only 255 bin centres. Two *legal* IDs, 31744 and 31745, share the upper
centre and must both be accepted.

| Synthetic continuation | Effect of selecting the last seven IDs and clipping |
|---|---|
| `[31872,31872,2]` | Four prompt IDs enter the action. The resulting numbers equal those for `[31745,31745,31745,31745,31872,31872,31745]`. |
| Seven IDs with Y = 31743 | Its index saturates to 254, just like legal Y = 31745. |
| Seven IDs with Y = 32000 | Its index saturates to 0, just like legal Y = 31999. |

All three malformed examples and their valid counterparts yield **identical
floating-point commands** within each pair. The numerical contract passes
both, by construction. The [opt-in token adapter](../experiments/robot/libero/action_tokens.py)
rejects each malformed sequence before accepting its coordinates. The tests
also execute the hash-checked original method body with synthetic generation
and small Python stand-ins for tensor and array operations. This is not an
execution of Torch, NumPy, Transformers or a checkpoint.

```bash
python3 -B -m reproduction.action_token_witnesses
python3 -B -m unittest reproduction.test_action_token_witnesses
```

A trusted capture provider can use the following interface. It must capture
**the same call's** prepared prompt (after the 29871 rule), full returned
sequence before clipping, tokenizer and effective decoder vocabulary sizes,
bin-edge count, EOS declaration and policy output. Inputs are single unpadded
rows, not nested batched tensors. The adapter checks consistency, not capture
authenticity.

```python
from experiments.robot.libero.action_tokens import GenerationEvidence, verify_generation

capture = GenerationEvidence(
    prepared_prompt=tuple(prepared_ids),
    full_sequence=tuple(returned_ids),
    tokenizer_vocab_size=tokenizer_vocab,
    decoder_vocab_size=effective_vocab,
    action_bin_edges=edge_count,
    eos_token_ids=tuple(eos_ids),
)
checked = verify_generation(bound_contract, policy_action.tolist(), capture)
```

If the caller has only the seven floats, `verify_generation(contract, action)`
raises an uncertified-evidence error. The [existing rollout loader](../experiments/robot/openvla_utils.py)
provides only floats. **No token capture was installed or enabled on it.**
The numeric flag and optional token adapter are distinct checks.

[Locked examples](TOKEN_EVIDENCE_LOCK.md) · [All numeric witnesses](results/action_token_witnesses_v1.json)

## Which archived outputs rule out short generation?

Only four hash-bound **task-6 pilot** traces enter this [locked check](TOKEN_EXCLUSION_LOCK.md).
The six synthetic witness sequences are not observations. None of the
official or local full-suite trials enter the count. Every pre-conversion
`policy_action` is checked against the training quantiles, mask, decoder
grid and corresponding `simulator_action`. Gripper polarity alone would
lose the information needed to distinguish bins.

For the decoder's single unpadded prompt-plus-continuation format, suppose
the effective vocabulary is 32000, the prepared prompt ends in 29871, and
the continuation has k = 1…6 IDs, ending in EOS below 31744 with no
post-padding. The suffix slice then puts 29871 at zero-based position
6−k and EOS at position 6. Both indices become 254. This requires a top
gripper bin **and** a top motion bin. Count the union across k.

| Pilot trace | Short stop excluded under these assumptions | Not excluded |
|---|---:|---:|
| Default 0 | 186 | 34 |
| Default 1 | 182 | 38 |
| Compatible 0 | 185 | 35 |
| Compatible 1 | 185 | 35 |
| **Total** | **738** | **142** |

**None of the four first actions is excluded.** Each meets the necessary
condition for k=6. Legal continuations can do that too. The training label
convention yields vocabulary 32000 (open label 1, digitization 256, ID
31744), and the source inserts 29871 when needed. But the actual per-call
vocabulary, generated lengths, EOS settings, and complete returned sequences
were not recorded. **No independent historical early-stop count is
available.** These are conditional exclusions, not detections.

A weaker check needs no assumption about EOS: for any effective vocabulary
V and this 256-edge decoder, an ID outside [V−256,V−1] must clip to bin
0 or 254. All seven bins were interior on 529 commands, excluding a selected
out-of-range ID there. The other 351 remain ambiguous. Looking at just the
six motion components excludes 605 and leaves 275 ambiguous. In-range IDs
also reach either edge. These statements concern only IDs in the selected
seven positions, not arbitrary earlier prompt tokens.

```bash
python3 -B -m reproduction.action_token_exclusions
python3 -B -m unittest reproduction.test_action_token_exclusions
```

[Exact per-trace counts, first commands and source hashes](results/action_token_exclusions_v1.json)
