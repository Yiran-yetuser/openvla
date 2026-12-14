"""Conditional token-collision tests. All generated sequences here are synthetic."""

import __future__
import ast
import json
import unittest
from dataclasses import replace
from types import SimpleNamespace

from experiments.robot.libero.action_tokens import checked_action_ids, verify_generation
from reproduction.action_token_witnesses import (
    CASES, PROMPT, SNAPSHOT, legacy_arithmetic, numeric_contract, replay, source_method, synthetic_capture,
)


class Vec(tuple):
    """Tiny elementwise arithmetic stand-in, limited to the pinned decoder's operations."""

    @property
    def shape(self):
        return (len(self),)

    def cpu(self):
        return self

    def numpy(self):
        return self

    def __getitem__(self, index):
        if isinstance(index, Vec):
            return Vec(tuple.__getitem__(self, i) for i in index)
        return tuple.__getitem__(self, index)

    def __add__(self, value):
        if isinstance(value, Vec):
            return Vec(a + b for a, b in zip(self, value, strict=True))
        return Vec(a + value for a in self)

    def __sub__(self, value):
        if isinstance(value, Vec):
            return Vec(a - b for a, b in zip(self, value, strict=True))
        return Vec(a - value for a in self)

    def __rsub__(self, value):
        return Vec(value - a for a in self)

    def __mul__(self, value):
        if isinstance(value, Vec):
            return Vec(a * b for a, b in zip(self, value, strict=True))
        return Vec(a * value for a in self)

    __rmul__ = __mul__


class Row:
    """Only batch-one indexing in the tested method is supported."""

    def __init__(self, data):
        self.data = data

    def __getitem__(self, key):
        row, col = key
        if row == slice(None) and col == -1:
            return self.data[-1]
        if row == 0 and isinstance(col, slice):
            return Vec(self.data[col])
        raise AssertionError(f"unexpected indexing: {key}")


def pinned_function():
    # Only the SHA-checked method body from the tracked task-6 decoder.
    # No downloaded code, checkpoint imports, PyTorch, or NumPy execution.
    backend = SimpleNamespace(
        array=Vec,
        clip=lambda xs, a_min, a_max: Vec(max(a_min, min(a_max, x)) for x in xs),
        ones_like=lambda xs, dtype: [True] * len(xs),
        where=lambda mask, a, b: Vec(x if flag else y for flag, x, y in zip(mask, a, b, strict=True)),
    )
    namespace = {"__builtins__": {"bool": bool}, "torch": SimpleNamespace(all=bool), "np": backend}
    module = ast.Module(body=[source_method()], type_ignores=[])
    code = compile(module, "<hash-checked-predict-action>", "exec", flags=__future__.annotations.compiler_flag)
    exec(code, namespace)
    return namespace["predict_action"]


def source_decode(predict, suffix):
    contract = numeric_contract()
    capture = synthetic_capture(suffix)

    def generate(inputs, max_new_tokens, **kwargs):
        if inputs.data != PROMPT or max_new_tokens != 7 or kwargs != {"do_sample": False}:
            raise AssertionError("unexpected synthetic generation request")
        return Row(capture.full_sequence)

    edges = tuple(i * (2 / 255) - 1 for i in range(256))
    mock = SimpleNamespace(
        generate=generate,
        get_action_dim=lambda key: 7,
        get_action_stats=lambda key: {"q01": contract.low, "q99": contract.high, "mask": [True] * 6 + [False]},
        vocab_size=32000,
        bin_centers=Vec((a + b) / 2 for a, b in zip(edges, edges[1:])),
    )
    return tuple(predict(mock, Row(PROMPT), unnorm_key=contract.key, do_sample=False))


class WitnessTests(unittest.TestCase):
    def test_legacy_source_body_matches_independent_replay_and_both_twins(self):
        data = replay()
        self.assertEqual(json.loads(SNAPSHOT.read_bytes()), data)
        predict = pinned_function()
        for name, suffix in CASES.items():
            with self.subTest(name=name):
                witness = data["cases"][name]
                actual = source_decode(predict, suffix)
                twin = source_decode(predict, witness["valid_twin_suffix"])
                self.assertEqual(actual, twin)
                self.assertEqual(actual, tuple(witness["identical_policy"]))
                self.assertEqual(len(actual), 7)

    def test_prompt_leak_by_short_continuation(self):
        row = replay()["cases"]["short_eos"]
        self.assertEqual(row["legacy_slice"][:4], list(PROMPT[-4:]))
        self.assertEqual(row["decoded_bins"], [254, 254, 254, 254, 127, 127, 254])
        self.assertIn("got 3", row["token_gate_rejection"])

    def test_all_legal_ids_in_each_position_and_both_top_aliases(self):
        for i in range(7):
            for token in range(31744, 32000):
                ids = [31872] * 7
                ids[i] = token
                self.assertEqual(checked_action_ids(synthetic_capture(ids)), tuple(ids))
        predict = pinned_function()
        twins = [(top,) * 7 for top in (31744, 31745)]
        outputs = [source_decode(predict, ids) for ids in twins]
        self.assertEqual(outputs[0], outputs[1])
        checked = [verify_generation(numeric_contract(), output, synthetic_capture(ids))
                   for output, ids in zip(outputs, twins)]
        self.assertNotEqual(checked[0].token_ids, checked[1].token_ids)

    def test_all_malformed_lengths_and_full_length_eos(self):
        for length in (0, 1, 2, 3, 4, 5, 6, 8, 9):
            with self.subTest(length=length), self.assertRaisesRegex(ValueError, "newly generated"):
                checked_action_ids(synthetic_capture((31872,) * length))
        with self.assertRaisesRegex(ValueError, "EOS inside"):
            checked_action_ids(synthetic_capture((31872,) * 6 + (2,)))

    def test_invalid_action_id_at_every_position(self):
        for i in range(7):
            for token in (0, 2, 31743, 32000, 2 ** 32, -1, True, 31872.0, [31872]):
                ids = [31872] * 7
                ids[i] = token
                with self.subTest(axis=i, token=token), self.assertRaises(ValueError):
                    checked_action_ids(synthetic_capture(ids))

    def test_missing_prompt_or_wrong_metadata(self):
        valid = synthetic_capture((31872,) * 7)
        for change in ({"prepared_prompt": ()}, {"prepared_prompt": PROMPT[:-1]},
                       {"full_sequence": (17,) + valid.full_sequence[1:]},
                       {"full_sequence": (31872,) * 7}, {"eos_token_ids": ()},
                       {"eos_token_ids": (31744,)}, {"action_bin_edges": 255},
                       {"tokenizer_vocab_size": 32001}, {"decoder_vocab_size": 32064}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                checked_action_ids(replace(valid, **change))

    def test_never_infer_tokens_from_an_opaque_action(self):
        contract = numeric_contract()
        valid = synthetic_capture((31872,) * 7)
        _, _, policy = legacy_arithmetic(valid.full_sequence, contract)
        with self.assertRaisesRegex(ValueError, "uncertified"):
            verify_generation(contract, policy)
        mismatched = synthetic_capture((31871,) + (31872,) * 6)
        with self.assertRaisesRegex(ValueError, "token/action mismatch"):
            verify_generation(contract, policy, mismatched)
        good = verify_generation(contract, policy, valid)
        self.assertEqual(good.expected_simulator[-1], 1)

    def test_legal_id_is_not_a_valid_gripper_decision_by_itself(self):
        contract = numeric_contract()
        trace = synthetic_capture((31872,) * 6 + (31999,))
        _, _, values = legacy_arithmetic(trace.full_sequence, contract)
        self.assertEqual(checked_action_ids(trace)[-1], 31999)
        with self.assertRaisesRegex(ValueError, "invalid gripper"):
            verify_generation(contract, values, trace)


if __name__ == "__main__":
    unittest.main()
