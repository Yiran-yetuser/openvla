from copy import deepcopy
from itertools import product

import numpy as np
import pytest

from vla_stall import crossover, evidence, score, study
from vla_stall.decoder import FIRST_ID, AxisDecoder
from vla_stall.libero import LIBERO_REV, PINS
from vla_stall.probe import case
from vla_stall.rollout import run, shared
from vla_stall.tests.test_once import GRID
from vla_stall.tests.test_rollout import World


def policy(rgb, method, pulse):
    cols = np.argmin(abs(GRID), axis=1)
    cols[-1] = 0
    ev = []
    if pulse and method in {"mask", "mass"}:
        dec = AxisDecoder(PINS["action"], method)
        p = np.zeros(256, np.float32)
        p[cols[0]] = 0.38
        for x, weight in [(-0.08, 0.17), (0.1, 0.15), (0.2, 0.15), (0.3, 0.15)]:
            p[np.argmin(abs(GRID[0] - x))] = weight
        cols[0] = dec.choose(0, p, cols[0])
        ev = dec.evidence
    actions = GRID[np.arange(7), cols].tolist()
    actions[-1] = -1.0
    return dict(tokens=(cols + FIRST_ID).tolist(), action=actions, intervention=ev)


def trial():
    g, _ = run(World(), policy, "greedy")
    a, _ = run(World(), policy, "mask", g)
    b, _ = run(World(), policy, "mass", g)
    assert crossover.first_difference(a, b) == (20, "opposite_sign")
    return g, a, b


def test_switch_after_the_whole_command_retains_gate_and_uses_only_fresh_suffix():
    _, a, b = trial()
    ab = crossover.run(World(), policy, a, 20, "mass")
    assert ab["steps"] == 22 and ab["calls"] == 1
    assert ab["suffix"][0]["pulse"] == 1 and ab["suffix"][0]["action"][0] > 0.05
    assert crossover.inspect(a, 20, "mass", ab)["next_change"] == 21
    # B terminated exactly on the fork. BA must not query any further actions.
    ba = crossover.run(World(), lambda *_: pytest.fail("post-terminal call"), b, 20, "mask")
    assert ba["suffix"] == [] and ba["steps"] == 21
    assert crossover.inspect(b, 20, "mask", ba)["next_change"] is None
    with pytest.raises(ValueError, match="prefix"):
        crossover.run(World(drift=20), policy, a, 20, "mass")
    with pytest.raises(ValueError, match="terminal"):
        crossover.run(World(goal=16), policy, a, 20, "mass")
    with pytest.raises(ValueError, match="record"):
        crossover.inspect(a, 20, "mass", dict(ab, calls=5))
    wrong = deepcopy(ab)
    wrong["suffix"][0]["pulse"] = 0
    with pytest.raises(ValueError, match="gate"):
        crossover.inspect(a, 20, "mass", wrong)
    wrong = deepcopy(ab)
    wrong["suffix"][0]["rgb"] = "1" * 64
    with pytest.raises(ValueError, match="trajectories"):
        crossover.inspect(a, 20, "mass", wrong)


def test_decomposition_for_every_possible_binary_outcome():
    for aa, ab, ba, bb in product((0, 1), repeat=4):
        pattern = crossover.classify(aa, ab, ba, bb)
        row = dict(AA=aa, AB=ab, BA=ba, BB=bb, AB_calls=4, BA_calls=3, pattern=pattern)
        s = crossover.summarize([row])
        assert s["first_mean"] + s["continuation_mean"] == aa - bb
        assert s["executed_calls"] == 7 and sum(s["pattern"].values()) == 1
    assert crossover.classify(1, 1, 0, 0) == "first"
    assert crossover.classify(1, 0, 1, 0) == "continuation"
    assert crossover.classify(1, 0, 0, 1) == "interaction"
    assert crossover.classify(0, 0, 0, 0) == "unchanged"


def test_pack_rejects_missing_reversed_or_duplicate_interventions(tmp_path, monkeypatch):
    from vla_stall import METHODS

    root, release, out = (tmp_path / f for f in ("main", "results", "switched"))
    jobs = [study.metadata("dev", t, s, np.array([t, s]), "test") for t, s in study.keys("dev")]
    monkeypatch.setitem(study.GRID_SHA256, "dev", study.grid_digest(jobs))
    study.open_run(
        root,
        dict(
            split="dev",
            methods=list(METHODS),
            grid_sha256=study.grid_digest(jobs),
            libero=LIBERO_REV,
            weights=PINS["revision"],
            sources=study.source_hashes(),
        ),
    )
    g, a, b = trial()
    short, _ = run(World(goal=1), policy, "greedy")
    for i, job in enumerate(jobs):
        folder = root / case(job)
        folder.mkdir()
        base = g if i == 0 else short
        study.save_result(folder / "greedy.json.gz", job, base)
        for method in METHODS[1:]:
            alt = shared(method, base) if i else run(World(), policy, method, base)[0]
            study.save_result(folder / f"{method}.json.gz", job, alt)
    score.publish(root, release)
    evidence.pack(root, release, "dev")
    study.open_run(out, crossover.spec(release, "dev"))
    folder = out / case(jobs[0])
    folder.mkdir()
    for variant, source, target in (("AB", a, "mass"), ("BA", b, "mask")):
        r = crossover.run(World(), policy, source, 20, target)
        path = folder / f"{variant}.json.gz"
        study.save_result(path, dict(jobs[0], variant=variant), r)
        if variant == "AB":
            with pytest.raises(FileNotFoundError):
                crossover.pack(out, release, "dev")
        with pytest.raises(ValueError, match="identity"):
            crossover.read(path, dict(jobs[0], variant="wrong"), source, 20, target)
    s = crossover.pack(out, release, "dev")
    assert s == crossover.verify(release, "dev")
    assert s["n"] == s["pattern"]["unchanged"] == 1 and s["executed_calls"] == 1
    with pytest.raises(FileExistsError):
        crossover.pack(out, release, "dev")
