# Task 6: same-call token capture (CPU qualification lock)

This is a prospective instrumentation test, not another simulator result.
The prior `action_token_exclusions` interval is unchanged. Do **not** run the
historical closed-loop launcher again, change the decoder or quantization, or
reconstruct token IDs from saved coordinates.

- Keep the evaluator and its serialized records unchanged when the new option
  is off. When on, require the strict numeric pin, action traces, fail-fast,
  local-only loading and no W&B. Restrict it to the exact archived task-6
  step-050 LoRA configuration, paths and hashes: 12 base files plus the three
  inference inputs (adapter, configuration and statistics). Check loader and
  decoder source identity. Restrict the simulator request to trial 0 and/or 1,
  preserving the original wait, seed, transform, NF4, and explicit default
  versus k-bit-prepared path. Verify the instruction, initial-state identity
  and first image against the matching path and trial before policy queries.
- Use the existing loader, processor, get_action and predict_action code.
  Interpose a local receiver for predict_action only. It must forward exactly
  one call to generate bound to the **original** decoder, with arguments intact.
  Record the actual post-preparation prompt and returned sequence from that
  same call. No class/global mutation, forced generation options, fallback
  invocation, new model, optimizer update, download, or guessed payload.
- Accept only a known backend with a single complete sequence, validated by
  action_tokens plus the numeric and simulator checks. Persist accepted evidence
  in the corresponding action row. For an invalid sequence retain the available
  IDs and query identity in the error log, stop **before that policy step** and
  do not score the incomplete episode. Reject unknown implementations, missing
  IDs, wrong prefix, EOS/short replies and out-of-range IDs.
- CPU criterion: exercise the real evaluator and hash-matched function bodies
  with explicit stand-ins for dependencies, generation, assets and simulator.
  Equal legal suffixes must preserve policy and simulator commands and call
  counts with capture on vs off; distinct legal aliases must remain distinct
  in the trace. Verify negative controls, including missing assets before
  loading. Run normal and optimized Python. Any failed criterion is a technical
  stop, not a policy outcome. CPU tests cannot validate a live HF/PEFT stack,
  prove historical token identities, or explain the separate 5/500 result.
  No GPU or checkpoint run is authorized by this lock.

## CPU qualification result (lock 719723c)

The disabled-by-default `--capture_action_tokens True` path in
`experiments/robot/libero/run_libero_eval.py` is specific to this pilot. It also
requires `--trace_actions True`, `--fail_fast True`, the task-6
`--expected_action_contract_sha256` from [the numeric contract](LIBERO_ACTION_CONTRACT.md),
a matching archived configuration, offline HF and Transformers, and no W&B.
The original launcher remains closed. This is **not** a command to start a run.

- `python -B -m reproduction.action_token_capture` checks local presence only:
  13 of the 15 inference inputs were absent at qualification (all 12 base
  files and `adapter_model.safetensors`). Neither model loading nor a simulator
  run was attempted. Before a future load, the opt-in path checks both
  pinned manifests, source and function-body identity for the loader, backend
  versions and streamed input SHA-256s. Unmanifested loader overrides are
  rejected. A restored installation still needs independent qualification.
- `python -B -m unittest reproduction.test_action_token_capture` exercises
  11 CPU tests, also passed with `-O`. Both loader paths use the real evaluator
  and the recorded loader, prompt and prediction function bodies. Dependencies,
  model generation, filesystem inputs and simulator are controlled stand-ins.
  Enabling capture preserved the legal command, exact generation request and
  one call per policy query. The two equal-float suffixes ending in 31744
  versus 31745 remained distinguishable, including after prompt-tail insertion.
- Each completed trace includes `token_capture` manifest/source references and
  per-action `token_evidence` with prepared prompt and complete returned IDs.
  The deliberately truncated second call left only the first policy step
  executed, retained its accepted prefix and the second raw sequence in the
  rejection log, and did not score the episode. Missing IDs have no invented
  sequence; no second generation is attempted. Unknown versions, loader drift,
  bad asset identities, and mismatched initial-state or image controls stopped.
- These tests verify capture plumbing and failure handling only. They do not
  identify real historical tokens, establish live tokenizer/EOS compatibility,
  measure overhead, certify model/simulator behavior, or change a score.
  Function/manifest checks assume a trusted runtime, not protection against
  malicious replacement of globals, dependencies or files during loading.
