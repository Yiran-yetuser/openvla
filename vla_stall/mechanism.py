"""Describe the first decision at which mask and mass disagree under an identical history.

Later logits may depend on earlier interventions. Never compare them as if the two
policies were still looking at the same image and action prefix.
"""

from .decoder import MIN_SUPPORT, ODDS


def first_difference(mask, mass):
    if mask["shared"] and mass["shared"]:
        return -1, "no_alarm"
    for t, (left, right) in enumerate(zip(mask["trace"], mass["trace"], strict=False)):
        if left["rgb"] != right["rgb"] or left["eef"] != right["eef"]:
            raise ValueError("different observations before mask and mass diverged")
        if left["action"] == right["action"]:
            continue
        for a, b in zip(left["intervention"], right["intervention"], strict=False):
            axis = a["axis"]
            if (
                a["greedy"] != b["greedy"]
                or axis != b["axis"]
                or a["prob"] != b["prob"]
                or left["tokens"][:axis] != right["tokens"][:axis]
            ):
                return t, "unmatched"
            if a["selected"] == b["selected"]:
                continue
            if b["selected"] == b["greedy"]:
                weak, strong = sorted((b["negative"], b["positive"]))
                if strong < MIN_SUPPORT:
                    return t, "weak_support"
                if strong < ODDS * weak:
                    return t, "ambiguous_sign"
                return t, "unmatched"
            if a["selected"] == a["greedy"]:
                return t, "unmatched"
            if a["selected_value"] * b["selected_value"] < 0:
                return t, "opposite_sign"
            return t, "different_size"
        return t, "unmatched"
    if (mask["success"], mask["steps"]) != (mass["success"], mass["steps"]):
        raise ValueError("same actions, inconsistent endpoints")
    return -1, "same_actions"
