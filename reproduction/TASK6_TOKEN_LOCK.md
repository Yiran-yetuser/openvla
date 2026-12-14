# Locked diagnostic: do token gains translate into lower XYZ error?

**Scope.** Secondary, retrospective analysis of the tracked `clean_task_v1` archive at
`3870e6c8d26570a9a87dd66feffbff38284f14b2`. The historical aggregate validation
teacher accuracy (11.67% at initialization, 32.69% at 50 updates) and six-frame
6D errors are already known. This locks a new breakdown and comparison before
computing it, not before data collection. No tuning, retraining, inference, new
rollouts, or external inputs. This is **not** the 3,500-update adapter or the
official checkpoint. It is a fresh LoRA trained on a single task (LIBERO-Spatial
task 6) with 8 demonstration episodes. The two validation episodes were disjoint
from this tuning split, not necessarily from pretraining.

## Inputs and guards

Only these existing JSON files under `reproduction/results/` (SHA-256):

- `clean_task_split_audit_v1.json`: `ac28212331930ba991eabfb462f12558cc122e33d05d0145c8ac1fbcf906d41a`
- `clean_task_v1.json`: `6f50c115f7d0e01aff5d36dfe4c8bd984615348f8395c1aae9dffa20876dd25a`
- `clean_task_verification_v1.json`: `7643ffadef54d01a406bc342fab2fecfd3f3bb41ca31dc34dec682a11e5db1c4`

Use the training BF16-autocast path only, no center crop, NF4 without double
quantization. Compare **step 0 and step 50 only**, no intermediate checkpoint
selection. Check the archived verifier, split, exact coverage of each trajectory,
frame SHA and target consistency across steps, seven tokens per row, recorded
accuracy and fixed-frame identities. Verify the token convention on the six
fixed validation frames against raw actions and training-only statistics. Fail
closed on invalid input. Count any predicted out-of-action IDs, never drop them.

## Fixed decision and secondary checks

1. **Primary question.** On all 123 teacher-forced rows of **each** validation
   episode (394 and 212), does step 50 have strictly lower XYZ mean absolute
   decoded-bin error than **both** step 0 and the constant zero-translation
   baseline? Require both inequalities in both episodes. No pooling to rescue a
   miss. Zero means **raw** XYZ = (0,0,0), converted with the same per-axis
   training quantiles and tokenizer as the labels; not a zero normalized vector.
   Map each token ID t to the decoder index clip(32000 - t - 1, 0, 254).
   This accounts for the two IDs decoding to the top bin. Errors are in bins
   (multiply by 2/255 for normalized units), not metres or raw command units.
2. Report exact **token** match counts by XYZ, rotation and gripper, net changes
   from 0 to 50, and whole-XYZ exact matches. Separately report X, the first
   component and only prediction without earlier true action tokens in its prefix.
   Do not equate the teacher-forced XYZ triple with a generated command.
3. **Continuity control.** On steps t=1..122 only, compare step 50 against simply
   copying the previous demonstration's target at t-1 within the **same episode**,
   using identical XYZ-bin loss and exact matches. This is an oracle diagnostic;
   a deployed policy does not know the previous expert action.
4. **Autoregressive check.** Separately compare raw XYZ command MAE for step 0,
   step 50 and always-zero on all six archived fixed validation frames. Show
   results per episode and overall. Do not substitute this sample for 246 rows.

No p-values, independence assumption across frames, causal attribution, full-suite
or closed-loop claim. Even a primary pass cannot establish visual grounding.
