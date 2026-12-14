"""Optional, per-generation evidence checks for the pinned OpenVLA/LIBERO decoder.

The existing predict_action API returns only floats. Never infer an ID from a
coordinate or certify an opaque call. A capture provider must supply BOTH
sequences from the same generation, after prompt preparation and before clipping.
"""

from dataclasses import dataclass

from experiments.robot.libero.action_contract import EPS, ActionContract, numeric, require


@dataclass(frozen=True)
class GenerationEvidence:
    """One unpadded example, represented by flat Python integer sequences."""

    prepared_prompt: tuple
    full_sequence: tuple
    tokenizer_vocab_size: int
    decoder_vocab_size: int
    action_bin_edges: int
    eos_token_ids: tuple


@dataclass(frozen=True)
class CheckedAction:
    token_ids: tuple
    policy: tuple
    expected_simulator: tuple


def _ids(values, field):
    require(isinstance(values, (tuple, list)) and values and all(type(v) is int and v >= 0 for v in values),
            f"need a nonempty, flat integer {field}")
    return tuple(values)


def checked_action_ids(evidence):
    """Check structure before decoding. ID 31744 is legal despite the top-bin alias."""
    require(isinstance(evidence, GenerationEvidence), "uncertified: missing full generation evidence")
    sizes = (evidence.tokenizer_vocab_size, evidence.decoder_vocab_size, evidence.action_bin_edges)
    require(all(type(n) is int for n in sizes) and sizes == (32000, 32000, 256),
            "unsupported action vocabulary or grid")
    prompt = _ids(evidence.prepared_prompt, "prepared prompt")
    generated = _ids(evidence.full_sequence, "generation sequence")
    eos = _ids(evidence.eos_token_ids, "EOS declaration")
    require(all(t < 32000 for t in prompt) and prompt[-1] == 29871, "unexpected prepared prompt")
    require(all(t < 31744 for t in eos), "EOS conflicts with the token contract")
    require(generated[:len(prompt)] == prompt, "generation does not echo the prepared prompt")
    fresh = generated[len(prompt):]
    require(len(fresh) == 7, f"expected seven newly generated IDs, got {len(fresh)}")
    require(all(t not in eos for t in fresh), "EOS inside generated action")
    require(all(31744 <= t < 32000 for t in fresh), "non-action ID before clipping")
    return fresh


def verify_generation(contract, policy, evidence=None):
    """Check ID/action consistency for a supplied capture, not its source authenticity."""
    ids = checked_action_ids(evidence)
    require(isinstance(contract, ActionContract), "missing numeric action contract")
    values = numeric(policy, "policy action")
    for axis, token in enumerate(ids):
        # Only the two highest legal digitizations alias. No invalid ID reaches this point.
        index = min(31999 - token, 254)
        lo, hi = (contract.low[axis], contract.high[axis]) if axis < 6 else (-1., 1.)
        coordinate = lo + (index + 0.5) / 255 * (hi - lo)
        require(abs(coordinate - values[axis]) <= EPS, f"token/action mismatch on axis {axis}")
    return CheckedAction(ids, values, contract.expected_simulator(values))
