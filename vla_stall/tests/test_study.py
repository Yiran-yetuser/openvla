import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from vla_stall.rollout import run
from vla_stall.study import keys, load_result, metadata, open_run, save_result
from vla_stall.tests.test_rollout import World, policy


def test_holdout_is_exact_partition():
    dev, test = map(lambda x: set(keys(x)), ["dev", "test"])
    assert not dev & test
    assert len(dev) == 100 and len(test) == 400
    assert dev | test == {(t, s) for t in range(10) for s in range(50)}


def test_attribution_resume_and_truncation(tmp_path):
    job = metadata("dev", 0, 1, np.arange(8), "pick up")
    base, _ = run(World(), policy, "greedy")
    path = tmp_path / "case.json.gz"
    save_result(path, job, base)
    assert load_result(path, job, "greedy") == base
    with pytest.raises(FileExistsError):
        save_result(path, job, base)
    with pytest.raises(ValueError):
        load_result(path, dict(job, state=0), "greedy")
    with pytest.raises(ValueError):
        load_result(path, job, "crop")
    row = json.loads(gzip.decompress(path.read_bytes()))
    row["result"]["trace"].pop()
    path.write_bytes(gzip.compress(json.dumps(row).encode()))
    with pytest.raises(ValueError):
        load_result(path, job, "greedy")


def test_failed_resumes_do_not_overwrite_manifest(tmp_path):
    p = Path(tmp_path) / "run"
    open_run(p, {"split": "dev"})
    open_run(p, {"split": "dev"})
    with pytest.raises(ValueError):
        open_run(p, {"split": "test"})
    assert json.loads((p / "manifest.json").read_text())["split"] == "dev"


def test_grid_binds_state_bytes_language_and_order():
    from vla_stall.study import grid_digest

    a = metadata("dev", 0, 1, np.array([2, 1]), "target a")
    b = metadata("dev", 0, 2, np.array([4, 3]), "target b")
    expected = grid_digest([a, b])
    assert grid_digest([b, a]) != expected
    assert grid_digest([dict(a, instruction="target b"), b]) != expected
    assert grid_digest([dict(a, initial_sha256=b["initial_sha256"]), b]) != expected
