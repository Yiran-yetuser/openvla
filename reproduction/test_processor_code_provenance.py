"""Benign metadata only. No Transformers imports, processor calls, images or model files."""
from dataclasses import replace
from hashlib import sha256
from unittest import TestCase

from reproduction.processor_code_provenance import OXE, REGISTERED, Resolution, verify_processor_sources


FULL = "openvla/openvla-7b-finetuned-libero-spatial"
PIN = "1" * 40
LOCAL_BYTES, OXE_BYTES = b"synthetic registered bytes", b"synthetic external bytes"


def pair(selector):
    return {stage: Resolution(selector, f"{OXE}--processing_prismatic.{name}", True,
                              OXE + "/processing_prismatic.py", name, OXE_BYTES,
                              revision=PIN, resolved_commit=PIN)
            for stage, name in (("AutoProcessor", "PrismaticProcessor"),
                                ("AutoImageProcessor", "PrismaticImageProcessor"))}


def audit(rows, selector=FULL):
    return verify_processor_sources(rows, selector=selector, oxe_commit=PIN,
                                    oxe_sha256=sha256(OXE_BYTES).hexdigest(),
                                    registered_sha256=sha256(LOCAL_BYTES).hexdigest())


class ProcessorSourceTests(TestCase):
    def test_inheritance_is_literal_and_an_outer_pin_is_not_an_inner_pin(self):
        self.assertEqual(audit(pair(OXE), OXE)["AutoImageProcessor"]["commit"], PIN)
        for selector in (FULL, "/synthetic/snapshots/" + PIN):
            rows = pair(selector)
            with self.assertRaisesRegex(ValueError, "AutoProcessor: missing"):
                audit(rows, selector)
            rows["AutoProcessor"] = replace(rows["AutoProcessor"], code_revision=PIN)
            with self.assertRaisesRegex(ValueError, "AutoImageProcessor: missing"):
                audit(rows, selector)
            # Counterfactual independent child evidence, not stock forwarding.
            rows["AutoImageProcessor"] = replace(rows["AutoImageProcessor"], code_revision=PIN)
            self.assertEqual(audit(rows, selector)["AutoImageProcessor"]["code_revision"], PIN)

    def test_registered_child_is_independent_and_also_requires_bytes(self):
        rows = pair(FULL)
        rows["AutoProcessor"] = replace(rows["AutoProcessor"], code_revision=PIN)
        child = replace(rows["AutoImageProcessor"], origin=REGISTERED, resolved_commit=None, module_bytes=LOCAL_BYTES)
        rows["AutoImageProcessor"] = child
        with self.assertRaisesRegex(ValueError, "AutoImageProcessor: missing"):
            audit(rows)  # registration does not override a trusted external mapping
        for row in (replace(child, reference=None), replace(child, trust_remote_code=False)):
            rows["AutoImageProcessor"] = row
            self.assertEqual(audit(rows)["AutoImageProcessor"]["origin"], REGISTERED)
            rows["AutoImageProcessor"] = replace(row, module_bytes=LOCAL_BYTES + b"!")
            with self.assertRaisesRegex(ValueError, "bytes mismatch"):
                audit(rows)

    def test_no_inferred_child_no_trusting_a_commit_label_in_place_of_bytes(self):
        rows = pair(OXE)
        with self.assertRaisesRegex(ValueError, "both"):
            audit({"AutoProcessor": rows["AutoProcessor"]}, OXE)
        for change in ({"resolved_commit": "2" * 40}, {"module_bytes": OXE_BYTES + b"!"},
                       {"module_bytes": sha256(OXE_BYTES).hexdigest()}, {"origin": REGISTERED}):
            altered = replace(rows["AutoImageProcessor"], **change)
            with self.assertRaisesRegex(ValueError, "AutoImageProcessor"):
                audit({**rows, "AutoImageProcessor": altered}, OXE)
