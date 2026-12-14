import itertools
from copy import deepcopy

import pytest

from vla_stall import runtime, speed
from vla_stall.rollout import run
from vla_stall.tests.test_once import scripted
from vla_stall.tests.test_rollout import World


def test_timings_compare_total_time_on_identical_frames():
    assert speed.describe(list(range(1, 21)))["p95_us"] == 19
    assert speed.compare([100, 10], [50, 5])["speedup"] == 2
    assert speed.compare([100, 10], [5, 50])["speedup"] == 2
    with pytest.raises(ValueError):
        speed.compare([1], [1, 2])
    record = dict(
        steps=3,
        startup_us=1000,
        peak_allocated_bytes=20,
        times_us=dict(reference=[100, 100, 100], eager=[90, 90, 110], graph=[40, 40, 100], direct=[80, 80, None]),
    )
    outside = dict(steps=2, startup_us=None, peak_allocated_bytes=21, times_us=dict(graph=[30, 30]))
    result = speed.summarize([(dict(task=0), record), (dict(task=1), outside)])
    assert result["paired_ordinary"]["vs_graph"]["direct"]["speedup"] == 2
    assert result["paired_intervention_window"]["vs_graph"]["reference"]["speedup"] == 1
    assert result["paired_all"]["vs_graph"]["reference"]["speedup"] == round(300 / 180, 5)
    assert result["paired_starts"] == 1 and result["matched_action_tokens"] == 35
    assert result["first_graph_call"]["median_us"] == 1000
    assert result["graph_outside_panel"]["n"] == 2


class Toy:
    engine = "graph"
    captures = 0
    capture = None

    def __call__(self, rgb, method, pulse):
        if self.engine == "graph" and not self.capture:
            self.captures += 1
            self.capture = True
        return scripted(None, 0.1)(rgb, method, pulse)


@pytest.mark.parametrize("state", [0, 2])
def test_graph_episode_checks_every_observation_and_token(state, monkeypatch):
    job = dict(split="dev", task=0, state=state)
    base, _ = run(World(), scripted(None, 0.1), "greedy")
    original, _ = run(World(), scripted(None, 0.1), "mass", base)
    toy = Toy()
    monkeypatch.setattr(runtime, "direct", lambda obj, img: scripted(None, 0.1)(img, "greedy", 0)["action"])
    monkeypatch.setattr(runtime, "perf_counter_ns", itertools.count(1000, 10000).__next__)
    trial = runtime.episode(World(), toy, job, lambda: None, True)
    trial["peak_allocated_bytes"] = 1
    record = dict(result=trial, job=job)
    runtime.check_episode(record, job, original)
    assert toy.captures == 1 and trial["startup_us"] == 10
    if state == 0:
        assert trial["times_us"]["direct"] == [10] * 20 + [None]
    else:
        assert trial["times_us"] == dict(graph=[10] * 21)
    for k in ("rgb", "tokens", "score", "pulse", "eef", "action", "intervention"):
        wrong = deepcopy(original)
        wrong["trace"][4][k] = None if k != "score" else 0.1
        with pytest.raises(ValueError, match="different"):
            runtime.check_episode(record, job, wrong)
    trial["times_us"]["graph"][0] = None
    with pytest.raises(ValueError, match="timing"):
        runtime.check_episode(record, job, original)


def test_uninstrumented_control_must_match_and_never_edit(monkeypatch):
    monkeypatch.setattr(runtime, "direct", lambda p, rgb: [0.0] * 7)
    for pulse, error in [(0, "disagrees"), (1, "unwrapped")]:
        with pytest.raises(ValueError, match=error):
            runtime.measure(Toy(), None, pulse, ("direct", "graph"), lambda: None)


def test_balanced_order_contains_all_permutations():
    for pulse, n in [(True, 3), (False, 4)]:
        orders = runtime.ORDERS[pulse]
        assert len(set(orders)) == (6 if pulse else 24)
        for i in range(n):
            assert sum(row[i] == "graph" for row in orders) == len(orders) // n
        assert all(("direct" not in order) == pulse for order in orders)


def test_packed_runtime_refuses_to_publish_missing_and_modified_records(tmp_path, monkeypatch):
    import json

    import numpy as np

    from vla_stall import METHODS, evidence, score, study
    from vla_stall.libero import LIBERO_REV, PINS
    from vla_stall.rollout import shared

    root, result, out = (tmp_path / x for x in ("main", "results", "timings"))
    jobs = [study.metadata("dev", t, s, np.array([t, s]), "cpu fixture") for t, s in study.keys("dev")]
    monkeypatch.setitem(study.GRID_SHA256, "dev", study.grid_digest(jobs))
    config = dict(
        split="dev",
        grid_sha256=study.grid_digest(jobs),
        methods=list(METHODS),
        sources=study.source_hashes(),
        libero=LIBERO_REV,
        weights=PINS["revision"],
    )
    study.open_run(root, config)
    base, _ = run(World(goal=1), scripted(None, 0.1), "greedy")
    for job in jobs:
        folder = root / runtime.case(job)
        folder.mkdir()
        for method in METHODS:
            item = base if method == "greedy" else shared(method, base)
            study.save_result(folder / (method + ".json.gz"), job, item)
    score.publish(root, result)
    evidence.pack(root, result, "dev")
    study.open_run(out, runtime.spec(result, "dev"))
    monkeypatch.setattr(runtime, "direct", lambda obj, img: scripted(None, 0.1)(img, "greedy", 0)["action"])
    monkeypatch.setattr(runtime, "perf_counter_ns", itertools.count(1000, 10000).__next__)
    toy = Toy()
    for i, job in enumerate(jobs):
        if i == 99:
            with pytest.raises(ValueError, match="grid"):
                speed.pack(out, result, "dev")
        trial = runtime.episode(World(goal=1), toy, job, lambda: None, job["state"] == 0)
        trial["peak_allocated_bytes"] = 1
        study.save_result(out / (runtime.case(job) + ".json.gz"), job, trial)
    audit = speed.pack(out, result, "dev")
    assert speed.verify(result, "dev") == audit
    assert audit["paired_starts"] == 10 and audit["matched_action_tokens"] == 700
    assert audit["outside_by_gate"]["ordinary"]["n"] == 90
    assert audit["outside_by_gate"]["intervention_window"] == {"n": 0}
    with pytest.raises(FileExistsError):
        speed.pack(out, result, "dev")
    path = result / "speed-dev.json"
    data = json.loads(path.read_text())
    data["summary"]["matched_steps"] += 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="differs"):
        speed.verify(result, "dev")
