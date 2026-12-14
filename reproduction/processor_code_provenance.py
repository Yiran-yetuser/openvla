"""Opt-in audit of two *effective* processor resolutions, not a loader or runtime attestation.

Pass an independently trusted selector (e.g., ProcessorManifest.source), pins and
per-stage resolver evidence for the same query. Include actual resolved module
bytes, not a declared digest. No discovery, imports of model code or execution.
The caller must establish record authenticity, effective maps after config
precedence, and byte provenance. Tokenizer, model and dependency code are out
of scope. A bare dynamic module in a local directory is not a registered class
and is unsupported here.

Transformers v4.40.1, relative to https://github.com/huggingface/transformers/blob/v4.40.1/src/transformers/ :
- dynamic_module_utils.py L441-459: revision inheritance requires the same selector.
- models/auto/processing_auto.py L275-296: a trusted mapping wins, then code_revision
  is popped. Do NOT copy it into the child evidence.
- processing_utils.py L402-423,449-463 and models/auto/image_processing_auto.py
  L338-391: a nested AutoImageProcessor has its own dispatch if the processor
  uses that attribute (as does this project's PrismaticProcessor).
"""
from dataclasses import dataclass
from hashlib import sha256
from re import fullmatch
from typing import Optional

from experiments.robot.libero.processor_contract import require

OXE = "openvla/openvla-7b"
REGISTERED = "prismatic/extern/hf/processing_prismatic.py"
REGISTERED_SHA256 = "2474a5c3fdd4ff15234924636dc0ead6419c89f49699193be47dbb87510a5425"  # Git 07606dd
CLASSES = {"AutoProcessor": "PrismaticProcessor", "AutoImageProcessor": "PrismaticImageProcessor"}


@dataclass(frozen=True)
class Resolution:
    selector: str                    # actual pretrained_model_name_or_path
    reference: Optional[str]         # effective auto_map entry for this stage, or None
    trust_remote_code: Optional[bool]
    origin: str                      # project-relative file or repo ID + "/" + filename
    class_name: str
    module_bytes: bytes              # resolved source, never executed here
    revision: Optional[str] = None
    code_revision: Optional[str] = None
    resolved_commit: Optional[str] = None  # repository dispatch only


def verify_processor_sources(records, *, selector, oxe_commit=None, oxe_sha256=None,
                             registered_sha256=REGISTERED_SHA256):
    """Return source receipts only. A single top-level pin does not certify a cross-repo child."""
    require(type(records) is dict and records.keys() == CLASSES.keys(), "need both processor resolutions")
    require(type(selector) is str and selector.strip(), "missing trusted selector")
    receipt = {}
    for stage, name in CLASSES.items():
        row = records[stage]
        require(type(row) is Resolution and row.selector == selector and row.class_name == name,
                f"{stage}: selector or class mismatch")
        require(row.trust_remote_code is None or type(row.trust_remote_code) is bool, f"{stage}: ambiguous trust")
        require(row.reference is None or (type(row.reference) is str and row.reference.strip()),
                f"{stage}: ambiguous reference")
        require(type(row.module_bytes) is bytes and row.module_bytes, f"{stage}: need actual module bytes")
        digest = sha256(row.module_bytes).hexdigest()
        if row.reference is not None and row.trust_remote_code is True:
            ref = f"processing_prismatic.{name}"
            require(row.reference == f"{OXE}--{ref}" or (selector == OXE and row.reference == ref),
                    f"{stage}: unsupported dynamic reference")
            requested = row.code_revision
            if requested is None and selector == OXE:
                requested = row.revision
            require(type(oxe_commit) is str and fullmatch("[0-9a-f]{40}", oxe_commit)
                    and requested == oxe_commit, f"{stage}: missing or wrong code pin")
            require(row.origin == OXE + "/processing_prismatic.py" and row.resolved_commit == oxe_commit,
                    f"{stage}: resolved origin or commit mismatch")
            expected = oxe_sha256
        else:
            require(row.origin == REGISTERED and row.resolved_commit is None, f"{stage}: expected registered source")
            expected = registered_sha256
        require(type(expected) is str and digest == expected, f"{stage}: module bytes mismatch")
        receipt[stage] = {"selector": selector, "reference": row.reference, "trust_remote_code": row.trust_remote_code,
                          "revision": row.revision, "code_revision": row.code_revision, "origin": row.origin,
                          "class_name": name, "commit": row.resolved_commit, "sha256": digest}
    return receipt
