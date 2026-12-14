"""Synthetic metadata only, no optional dependencies or asset reads."""
from types import SimpleNamespace as NS
from unittest import TestCase

from reproduction.local_dq_pair import BASE, FIXED, LOCAL, PINS, Pair, digest


STATS = {"libero_spatial_no_noops": {"action": {"mask": [True] * 6 + [False],
                                                  "q01": [-1.] * 6 + [0.], "q99": [1.] * 7}}}
PLAN = {**FIXED, **{k: digest(k) for k in PINS}, "statistics": digest(STATS), "seed": 1001}
PRIOR = {"used_seeds": frozenset((7, 999)), "used_inputs": frozenset((digest("old"),))}


class Linear:
    def __init__(self, flag):
        self.compute_dtype = "torch.bfloat16"
        state = NS(nested=flag, state2=object() if flag else None, quant_type="nf4", dtype="torch.bfloat16",
                   shape=(16, 16), blocksize=64, absmax=NS(numel=lambda: 4))
        self.weight = NS(device="cuda:0", quant_state=state)


class Decoder:
    training = False
    is_loaded_in_4bit = True
    norm_stats = STATS

    def __init__(self, flag):
        q = NS(load_in_4bit=True, load_in_8bit=False, bnb_4bit_compute_dtype="torch.bfloat16",
               bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=flag)
        q.to_dict = lambda: {k: v for k, v in vars(q).items() if k != "to_dict"}
        self.config = NS(quantization_config=q)
        self.adapter = NS(lora_A={"default": object()}, lora_B={"default": object()},
                          disable_adapters=False, merged=False, active_adapters=["default"])
        self.layers = [("a", Linear(flag)), ("b", Linear(flag))]

    def predict_action(self):
        raise AssertionError("queries forbidden")

    def get_action_dim(self, key):
        return 7

    def get_action_stats(self, key):
        return STATS[key]["action"]

    def named_modules(self):
        return iter([("adapted", self.adapter), *self.layers])


def arm(flag):
    cfg = NS(seed=1001, load_in_4bit=True, load_in_8bit=False, center_crop=True, prepare_for_kbit_inference=False,
             bnb_double_quant=flag, pretrained_checkpoint=str(LOCAL), base_model_path=str(BASE),
             unnorm_key="libero_spatial_no_noops")
    decoder = Decoder(flag)
    model = NS(training=False, base_model=NS(model=decoder), predict_action=decoder.predict_action, norm_stats=STATS)
    return dict(measured=dict(PLAN), cfg=cfg, model=model, linear4bit=Linear)


class PairTests(TestCase):
    def test_one_ordered_pair_load_only(self):
        pair = Pair(PLAN, **PRIOR)
        pair.observe(**arm(False))
        with self.assertRaises(ValueError):
            pair.receipt()
        pair.observe(**arm(True))
        off, on = pair.receipt()["arms"]
        self.assertEqual(off["shared"], on["shared"])
        self.assertEqual((off["nested_layer_count"], on["nested_layer_count"]), (0, 2))
        self.assertIs(on["bnb_4bit_use_double_quant"], True)
        with self.assertRaises(ValueError):
            pair.observe(**arm(True))

    def test_no_prior_reuse_or_changed_manifest(self):
        for change in ({"seed": 999}, {"source_rgb": digest("old")}, {"queries": True}):
            with self.assertRaises(ValueError):
                Pair({**PLAN, **change}, **PRIOR)
        for key in PINS:
            pair, row = Pair(PLAN, **PRIOR), arm(False)
            row["measured"][key] = digest("changed")
            with self.assertRaisesRegex(ValueError, "side variable"):
                pair.observe(**row)

    def test_cli_only_drift_and_nested_state_fail_before_receipt(self):
        for fault in ("no_model", "no_config", "mismatch", "empty", "reordered", "mixed", "extra_setting", "disabled"):
            pair, row = Pair(PLAN, **PRIOR), arm(True)
            pair.observe(**arm(False))
            base = row["model"].base_model.model
            if fault == "no_model":
                row["model"] = None
            if fault == "no_config":
                del base.config.quantization_config
            if fault == "mismatch":
                base.config.quantization_config.bnb_4bit_use_double_quant = False
            if fault == "empty":
                base.layers.clear()
            if fault == "reordered":
                base.layers.reverse()
            if fault == "mixed":
                base.layers[1][1].weight.quant_state.state2 = None
            if fault == "extra_setting":
                base.config.quantization_config.other = 1
            if fault == "disabled":
                base.adapter.disable_adapters = True
            with self.assertRaises(ValueError, msg=fault):
                pair.observe(**row)
            with self.assertRaises(ValueError):
                pair.observe(**arm(True))  # no replacing a failed arm
