"""A single-translation-token intervention for the original OpenVLA action vocabulary.

All thresholds are in *denormalized LIBERO command units*. Only invoked during a
camera-triggered pulse. Model scores for later tokens are conditional on the edit.
"""

import numpy as np

FIRST_ID = 32000 - 256
STOP_ID = 32000
STILL = 0.02
MOVE = 0.05
MIN_SUPPORT = 0.05
ODDS = 2.0


def action_grid(stats):
    """Model token ID in ascending order -> seven physical command tables."""
    low, high = (np.asarray(stats[k], dtype=np.float64) for k in ("q01", "q99"))
    mask = np.asarray(stats["mask"])
    if (
        low.shape != (7,)
        or high.shape != (7,)
        or mask.tolist() != [True] * 6 + [False]
        or not np.isfinite([low, high]).all()
        or not np.all(high > low)
    ):
        raise ValueError("invalid LIBERO action statistics")
    edges = np.linspace(-1, 1, 256)
    mid = (edges[1:] + edges[:-1]) / 2
    # The top two digitization labels map to the same last interval in OpenVLA.
    normalized = mid[np.minimum(np.arange(255, -1, -1), 254)]
    raw = 0.5 * (normalized[None, :] + 1) * (high - low)[:, None] + low[:, None]
    return np.where(mask[:, None], raw, normalized)


def decision(x, prob, greedy, method):
    """Select a column in a monotone physical action table. Keep absolute, full-vocabulary support."""
    if method not in {"mask", "mass"}:
        raise ValueError("unknown decoding rule")
    if abs(x[greedy]) > STILL:
        return greedy
    if method == "mask":
        # Simple ablation: suppress the stationary band, pick a single highest remaining bin.
        eligible = np.where(np.abs(x) >= MOVE, prob, 0.0)
        return int(eligible.argmax()) if eligible.max() > 0 else greedy
    pos = np.where(x >= MOVE, prob, 0.0)
    neg = np.where(x <= -MOVE, prob, 0.0)
    winner, loser = (pos, neg) if pos.sum() >= neg.sum() else (neg, pos)
    if winner.sum() < max(MIN_SUPPORT, ODDS * loser.sum()):
        return greedy
    # Conditional L1 minimizer on the supported side. A median cannot land in
    # an unsupported gap as an expectation over disjoint motion modes can.
    return int(np.searchsorted(np.cumsum(winner), winner.sum() / 2))


class AxisDecoder:
    """One instance per action. If a translation is underway, leave its continuation alone."""

    def __init__(self, stats, method):
        self.grid = action_grid(stats)
        self.method = method
        self.closed = False
        self.evidence = []
        self.axis = 0

    def choose(self, axis, prob, greedy):
        if not 0 <= axis < 7 or not 0 <= greedy < 256:
            raise ValueError("invalid translation index or OpenVLA token")
        if self.closed or axis >= 3:
            return greedy
        if prob.shape != (256,) or not np.isfinite(prob).all() or np.any(prob < 0):
            raise ValueError("invalid action probabilities")
        # Preserve float32 prediction values, but accumulate support in float64 so
        # the evidence can be replayed across different NumPy reduction kernels.
        prob = np.asarray(prob, dtype=np.float64)
        x = self.grid[axis]
        choice = decision(x, prob, greedy, self.method)
        self.evidence.append(
            {
                "axis": axis,
                "prob": prob.tolist(),
                "greedy": int(greedy + FIRST_ID),
                "selected": int(choice + FIRST_ID),
                "negative": float(prob[x <= -MOVE].sum()),
                "positive": float(prob[x >= MOVE].sum()),
                "greedy_value": float(x[greedy]),
                "selected_value": float(x[choice]),
            }
        )
        self.closed = abs(x[choice]) > STILL
        return choice

    def __call__(self, input_ids, scores):
        """Hugging Face LogitsProcessor protocol. Hugging Face calls this once per generated token."""
        import torch

        axis = self.axis
        self.axis += 1
        if scores.ndim != 2 or scores.shape[0] != 1 or axis >= 7:
            raise ValueError("expected one batch of seven OpenVLA tokens")
        if self.closed or axis >= 3:
            return scores
        greedy = int(scores[0].argmax().item()) - FIRST_ID
        prob = torch.softmax(scores[0].float(), dim=0)[FIRST_ID:STOP_ID].cpu().numpy()
        choice = self.choose(axis, prob, greedy)
        if choice == greedy:
            return scores
        out = torch.full_like(scores, -torch.inf)
        out[0, FIRST_ID + choice] = 0.0
        return out


def verify_pulse(stats, method, evidence, tokens):
    """Replay every examined axis using its original 256-bin marginal, including abstentions."""
    decoder = AxisDecoder(stats, method)
    if not 1 <= len(evidence) <= 3:
        raise ValueError("incomplete translation evidence")
    for axis, row in enumerate(evidence):
        p = np.asarray(row["prob"], dtype=np.float32)
        greedy = row["greedy"] - FIRST_ID
        if not 0 <= greedy < 256 or p.shape != (256,) or p[greedy] != p.max() or not 0 < p.sum() <= 1.0001:
            raise ValueError("invalid argmax or probability mass")
        choice = decoder.choose(axis, p, greedy)
        if tokens[axis] != choice + FIRST_ID:
            raise ValueError("unexpected emitted token")
    if decoder.evidence != evidence or (not decoder.closed and len(evidence) != 3):
        raise ValueError("evidence is inconsistent with decoder decisions")
