import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from vla_stall.libero import configure, shift, verify_weights


def test_invalid_weights_never_load(tmp_path):
    b = b"xyz"
    (tmp_path / "file").write_bytes(b)
    verify_weights(tmp_path, {"file": hashlib.sha256(b).hexdigest()})
    (tmp_path / "file").write_bytes(b"zyx")
    with pytest.raises(ValueError, match="file"):
        verify_weights(tmp_path, {"file": hashlib.sha256(b).hexdigest()})


def test_io_isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("LIBERO_CONFIG_PATH", str(tmp_path / "private"))
    root = tmp_path / "LIBERO" / "libero" / "libero"
    for d in ["assets", "bddl_files", "init_files"]:
        (root / d).mkdir(parents=True)
    p = configure(tmp_path)
    assert not (tmp_path / "private").exists()
    conf = json.loads(p.read_text())
    assert Path(conf["init_states"]) == root / "init_files"
    assert configure(tmp_path) == p
    p.write_text("{}")
    with pytest.raises(ValueError):
        configure(tmp_path)


def test_geometry():
    bounds = [shift(i) for i in range(4)]
    for box in bounds:
        assert all(0 <= x <= 1 for x in box)
        y, x, y1, x1 = box
        assert (y1 - y) * (x1 - x) == pytest.approx(0.90)
    assert len(set(bounds)) == len(bounds)
    assert np.allclose(np.add(bounds[0][:2], bounds[0][2:]), 1)
