import json
from copy import deepcopy
from zipfile import ZipFile

import numpy as np
import pytest

from vla_stall import METHODS, card, commands, evidence, score, study
from vla_stall.libero import LIBERO_REV, PINS
from vla_stall.monitor import PulseGate
from vla_stall.probe import case
from vla_stall.rollout import run, shared
from vla_stall.sensors import streams
from vla_stall.tests.test_once import scripted
from vla_stall.tests.test_rollout import World


class MovingView(World):
    def observe(self):
        return np.full((224, 224, 3), 8 * self.t % 256, np.uint8), [0.0, 0.0, 0.0]


def test_command_gate_timing_threshold_and_online_history():
    rows = [dict(action=[0.125, 0, 0, 2, 2, 2, 1], score=None) for _ in range(20)]
    assert commands.previous_motion(rows[:19]) is None
    assert commands.previous_motion(rows) == 0.125
    # Only the 20 preceding XYZ values matter, not their gripper or current time.
    rows.extend(dict(action=[0, 0, 0, 2, 2, 2, 1], score=None) for _ in range(21))
    offline = streams(rows)["command"]
    for t in range(20, len(rows)):
        assert commands.previous_motion(rows[:t]) == -offline[t]
    assert commands.previous_motion(rows[:40]) == 0
    gate = PulseGate(threshold=commands.THRESHOLD)
    assert not gate.advance(commands.THRESHOLD)
    assert gate.advance(np.nextafter(commands.THRESHOLD, 0))


def test_otherwise_identical_policy_can_trigger_even_when_rgb_never_warns():
    base, _ = run(MovingView(), scripted(None, 0.1), "greedy")
    result = commands.run(MovingView(), scripted(None, 0.1))
    assert base["first"] is None and result["first"] == 20
    assert commands.inspect(base, result) == dict(
        command=1,
        command_steps=21,
        command_calls=21,
        command_diverged=20,
        command_edits=1,
        command_active=1,
    )
    wrong = deepcopy(result)
    wrong["trace"][20]["score"] += 1e-6
    with pytest.raises(ValueError, match="score or pulse"):
        commands.inspect(base, wrong)
    wrong = commands.run(MovingView(), scripted(None, 0.1))
    wrong["trace"][20]["intervention"][0]["positive"] += 0.25
    with pytest.raises(ValueError, match="evidence"):
        commands.inspect(base, wrong)
    wrong = commands.run(World(), scripted(None, 0.1))
    with pytest.raises(ValueError, match="trajectories"):
        commands.inspect(base, wrong)
    for changed in (dict(calls=1), dict(success=False), dict(first=19), dict(shared=True)):
        with pytest.raises(ValueError):
            commands.inspect(base, dict(result, **changed))


def test_controller_uses_own_previous_edits_and_expires():
    base, _ = run(World(goal=999), scripted(None, -0.45), "greedy")
    result = commands.run(World(goal=999), scripted(None, -0.45))
    checked = commands.inspect(base, result)
    assert checked["command"] == 0 and checked["command_steps"] == 220
    assert checked["command_edits"] == checked["command_active"] == 9
    assert result["trace"][20]["pulse"] == 1
    assert result["trace"][23]["pulse"] == 0 and result["trace"][23]["score"] > commands.THRESHOLD
    assert result["trace"][-1]["pulse"] == 0
    wrong = deepcopy(result)
    wrong["trace"][2]["intervention"] = result["trace"][20]["intervention"]
    with pytest.raises(ValueError, match="unexpected command intervention"):
        commands.inspect(base, wrong)


def test_summarize_counts_early_only_on_entire_denominator():
    common = dict(
        first=-1,
        command_first=-1,
        command=1,
        mass=1,
        greedy=1,
        greedy_steps=90,
        mass_steps=90,
        command_active=0,
        command_edits=0,
        command_steps=90,
        command_calls=0,
        command_diverged=-1,
        mass_edits=0,
    )
    early = dict(
        common,
        first=20,
        command_first=35,
        greedy=0,
        greedy_steps=220,
        mass_steps=115,
        command_edits=2,
        command_calls=90,
        command_diverged=35,
        mass_edits=1,
        command_active=3,
    )
    late = dict(common, first=22, mass=0, mass_steps=220, mass_edits=4)
    table = commands.summarize([common, early, late])
    assert table["rgb_later"]["mass_vs_greedy"]["harmed"] == 1
    assert table["overlap"]["command_only"]["n"] == 0
    assert table["derived_startup"]["vs_greedy"]["n"] == 3
    assert table["derived_startup"]["vs_greedy"]["intervention"] == 3
    assert table["derived_startup"]["direct_edits"] == 1
    assert table["derived_startup"]["policy_steps"] == 295
    assert table["all"]["mass_vs_greedy"]["intervention"] == 2
    assert table["all"]["command_vs_mass"]["rescued"] == 1
    assert table["executed_calls"] == 90 and table["policy_steps"] == 270


def test_complete_archive_shares_only_nontriggered_states(tmp_path, monkeypatch):
    original, release, out = (tmp_path / x for x in ("primary", "release", "command"))
    jobs = [study.metadata("dev", t, s, np.array([t, s]), "test") for t, s in study.keys("dev")]
    monkeypatch.setitem(study.GRID_SHA256, "dev", study.grid_digest(jobs))
    study.open_run(
        original,
        dict(
            split="dev",
            methods=list(METHODS),
            grid_sha256=study.grid_digest(jobs),
            libero=LIBERO_REV,
            weights=PINS["revision"],
            sources=study.source_hashes(),
        ),
    )
    short, _ = run(MovingView(goal=1), scripted(None, 0.1), "greedy")
    triggered, _ = run(MovingView(), scripted(None, 0.1), "greedy")
    for i, job in enumerate(jobs):
        folder = original / case(job)
        folder.mkdir()
        base = triggered if i == 2 else short
        study.save_result(folder / "greedy.json.gz", job, base)
        for method in METHODS[1:]:
            study.save_result(folder / f"{method}.json.gz", job, shared(method, base))
    score.publish(original, release)
    evidence.pack(original, release, "dev")
    study.open_run(out, commands.spec(release, "dev"))
    with pytest.raises(FileNotFoundError):
        commands.pack(out, release, "dev")
    assert not (release / "commands-dev.zip").exists()
    folder = out / case(jobs[2])
    folder.mkdir()
    study.save_result(
        folder / "command.json.gz", dict(jobs[2], variant="command"), commands.run(MovingView(), scripted(None, 0.1))
    )
    summary = commands.pack(out, release, "dev")
    assert commands.verify(release, "dev") == summary
    episodes = card.episodes(release, "dev")
    assert episodes[2]["command_first"] == 20 and episodes[1]["command_first"] == -1
    assert card.controls(episodes)["command"] == summary["all"]["command_vs_greedy"]
    assert summary["alarmed"] == 1 and summary["executed_calls"] == 21
    assert summary["overlap"]["command_only"]["n"] == 1
    assert summary["all"]["command_vs_greedy"]["n"] == 100
    with pytest.raises(FileExistsError):
        commands.pack(out, release, "dev")
    path = release / "commands-dev.json"
    data = json.loads(path.read_text())
    data["triggered"][0]["state"] += 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="accounting"):
        card.episodes(release, "dev")
    with pytest.raises(ValueError, match="summary differs"):
        commands.verify(release, "dev")
    with ZipFile(release / "commands-dev.zip", "a") as bundle:
        bundle.writestr("unrequested.json", b"{}")
    with pytest.raises(ValueError, match="extra"):
        commands.verify(release, "dev")
