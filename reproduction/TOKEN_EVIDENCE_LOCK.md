# Locked CPU challenge: valid coordinates without valid generated tokens

The [HF decoder](../prismatic/extern/hf/modeling_prismatic.py) at `15e82e8`
has SHA-256 `9ce241c5ca09a4bed73654d0ca509baaff0fc5887d0bdd62e360ca8254f7794a`,
the same as the modeling file in the archived task-6 base manifest. It selects
the last action_dim entries of a generation sequence, then clips the decoded
indices. The project loader invokes predict_action and receives only the
continuous action. No historical AR token stream, restored model or live
generation runtime is available.

**Question:** given a one-row prompt-plus-continuation sequence, can a short
continuation or a non-action ID produce exactly the same finite seven numbers
as a fully valid continuation and pass the previously pinned action contract?
These are synthetic inputs. Do not estimate real occurrence, attribute a
historical failure, or claim a runtime fix.

- Use effective tokenizer and decoder vocabulary 32000, 256 bin edges,
  seven axes, one prepared prompt [1,101,102,103,104,105,29871] and **synthetic**
  EOS ID 2. Action IDs 31744 through 31999 are legal; 31744 and 31745
  intentionally share the top bin.
- Before computing the witness outputs, fix three malformed continuations:
  [31872,31872,2] (early stop), a seven-ID continuation with 31743 in Y,
  and the same seven-ID continuation with 32000 in Y. The other XYZ and
  rotation IDs are 31872 and the gripper is 31744. Construct valid twins
  by replacing low illegal IDs with 31745 and high illegal IDs with 31999
  in the legacy seven-entry slice. Check coordinate equality and the original
  numerical contract, not just the number of returned entries.
- A separate opt-in adapter may accept only an exact prepared prompt echo
  followed by seven fresh integer action IDs, with compatible vocabulary,
  grid, declared EOS and matching decoded policy values. It must refuse
  missing evidence, ambiguous lengths, malformed IDs and changed coordinates.
  Validate both upper aliases, all legal IDs at the token layer, and the
  existing gripper convention independently. Do not reconstruct evidence
  by inverting coordinates.
- Preserve the historical loader, decoder, runner and archived evidence.
  A source-matched arithmetic or synthetic runtime probe is not a model run.
  If a live implementation cannot provide the required per-call evidence,
  report it as uncertified and deliver only the tested adapter interface.
