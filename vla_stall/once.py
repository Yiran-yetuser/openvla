"""One direct translation edit per episode and a magnitude-matched reverse-direction control.

The model generates the other six tokens normally, conditioned on the emitted prefix.
The proposed token and emitted token are logged separately for the reverse arm.
"""

import numpy as np

from .decoder import FIRST_ID, MOVE, AxisDecoder, action_grid, verify_pulse
from .libero import PINS, Policy
from .score import compare_traces, verify_commands

VARIANTS = ("single", "reverse")


def signed_pair(grid, proposal):
    """Select an opposite-sign command from the same axis. Reject a poor magnitude match in BOTH arms."""
    axis = proposal["axis"]
    x = grid[axis]
    y = x[proposal["selected"] - FIRST_ID]
    if not 0 <= axis < 3 or abs(y) < MOVE:
        raise ValueError("expected a nonstationary translation")
    cost = np.where((np.abs(x) >= MOVE) & (x * y < 0), np.abs(x + y), np.inf)
    col = int(cost.argmin())
    interval = float((x[0] - x[-1]) / (len(x) - 2))  # First two IDs share a decoded value.
    if cost[col] > interval + 1e-12:
        return None
    return dict(
        axis=axis,
        single=proposal["selected"],
        reverse=col + FIRST_ID,
        single_value=float(y),
        reverse_value=float(x[col]),
        mismatch_bins=float(cost[col] / interval),
    )


def changed(evidence):
    return next((e for e in evidence if e["greedy"] != e["selected"]), None)


class SignedEdit:
    """Read the preceding AxisDecoder's decision, before TokenLog records the final emission."""

    def __init__(self, decoder, variant):
        self.decoder = decoder
        self.variant = variant

    def __call__(self, input_ids, scores):
        i = self.decoder.axis - 1
        if i >= len(self.decoder.evidence):
            return scores
        e = self.decoder.evidence[i]
        if e["selected"] == e["greedy"]:
            return scores
        pair = signed_pair(self.decoder.grid, e)
        token = pair[self.variant] if pair else e["greedy"]
        if token == e["selected"]:
            return scores
        out = scores.new_full(scores.shape, -float("inf"))
        out[0, token] = 0.0
        return out


class OncePolicy(Policy):
    def begin(self, instruction, variant):
        if variant not in VARIANTS:
            raise ValueError("unknown signed control")
        self.instruction, self.variant, self.consumed = instruction, variant, False

    def predict_action(self, **kwargs):
        if isinstance(self.processors[0], AxisDecoder):
            self.processors.insert(1, SignedEdit(self.processors[0], self.variant))
        return super().predict_action(**kwargs)

    def __call__(self, rgb, method, pulse):
        if self.consumed or not pulse:
            return super().__call__(rgb, "greedy", 0)
        step = super().__call__(rgb, "mass", pulse)
        self.consumed = changed(step["intervention"]) is not None
        return step


def inspect(base, original, result, variant):
    """Recompute the proposal and compare it to the primary mass branch only up to its first edit."""
    if variant not in VARIANTS or result["method"] != "mass" or result["shared"]:
        raise ValueError("expected an alarmed one-edit branch")
    grid = action_grid(PINS["action"])
    trace = result["trace"]
    verify_commands(trace, grid)
    first = compare_traces(base, result)
    record = dict(step=-1, pair=None)
    for t, step in enumerate(trace):
        evidence = step["intervention"]
        if record["step"] >= 0 or not step["pulse"]:
            if evidence:
                raise ValueError("unexpected secondary proposal")
            continue
        ref = original["trace"][t]
        if (step["rgb"], step["eef"], evidence) != (ref["rgb"], ref["eef"], ref["intervention"]):
            raise ValueError("proposal did not arise under the identical pre-edit history")
        proposal = changed(evidence)
        tokens = step["tokens"].copy()
        if proposal:
            axis = proposal["axis"]
            pair = signed_pair(grid, proposal)
            target = pair[variant] if pair else proposal["greedy"]
            if tokens[axis] != target or tokens[:axis] != ref["tokens"][:axis]:
                raise ValueError("wrong signed token or prefix")
            # The evidence records what the original decoder proposed before the signed control.
            tokens[axis] = proposal["selected"]
            record = dict(step=t, pair=pair)
            if pair and variant == "single" and step["tokens"] != ref["tokens"]:
                raise ValueError("unchanged first proposal produced a different action")
        elif tokens != ref["tokens"]:
            raise ValueError("changed tokens before the proposed edit")
        verify_pulse(PINS["action"], "mass", evidence, tokens)
    if first != (record["step"] if record["pair"] else None):
        raise ValueError("first actual change and signed intervention disagree")
    return record
