import copy

import pytest

from vla_stall.rollout import run
from vla_stall.score import checked_grid, compare_traces, exact, paired
from vla_stall.tests.test_rollout import World, policy


def test_switches_not_independent_episodes_or_frames():
    assert exact(0, 0) == 1
    assert exact(6, 0) == 0.03125
    assert exact(1, 5) == exact(5, 1) == 0.21875
    result = paired([(True, True)] * 10 + [(False, False)] * 8 + [(False, True)] * 5 + [(True, False)])
    assert (result["n"], result["control"], result["intervention"]) == (24, 11, 15)
    assert result["rescued"] == 5 and result["harmed"] == 1
    assert result["delta_pp"] == pytest.approx(100 / 6, abs=0.0001)
    assert result["exact_p"] == 0.21875
    with pytest.raises(ValueError):
        paired([])


def test_never_infer_gain_from_different_dynamics():
    base, _ = run(World(goal=23), policy, "greedy")
    alt, _ = run(World(goal=23), policy, "mass", base)
    assert compare_traces(base, alt) == 20
    bad = copy.deepcopy(alt)
    bad["trace"][20]["rgb"] = "changed"
    with pytest.raises(ValueError):
        compare_traces(base, bad)
    same = copy.deepcopy(base)
    same["success"] = False
    with pytest.raises(ValueError):
        compare_traces(base, same)


def test_account_for_every_state_in_frozen_grid():
    rows = [{"task": t, "state": s} for t in range(10) for s in range(10)]
    checked_grid(rows, "dev")
    with pytest.raises(ValueError):
        checked_grid([*rows[1:], rows[-1]], "dev")
    with pytest.raises(ValueError):
        checked_grid(rows, "test")


def test_sham_reruns_the_suffix_instead_of_reusing_control():
    calls = []

    def counted(*args):
        calls.append(args[1])
        return policy(*args)

    base, _ = run(World(), counted, "greedy")
    sham, _ = run(World(), counted, "sham", base)
    assert compare_traces(base, sham) is None
    assert calls.count("sham") == sham["calls"] == 3
    assert not sham["shared"] and sham["steps"] == 23


def test_release_round_trip_with_identity_branches(tmp_path, monkeypatch):
    import numpy as np

    from vla_stall import METHODS
    from vla_stall.__main__ import table
    from vla_stall.decoder import FIRST_ID, action_grid
    from vla_stall.evidence import pack, verify
    from vla_stall.libero import LIBERO_REV, PINS
    from vla_stall.rollout import shared
    from vla_stall.score import check, publish
    from vla_stall.study import GRID_SHA256, grid_digest, keys, metadata, open_run, save_result, source_hashes

    run_dir = tmp_path / "sim"
    jobs = [metadata("dev", t, s, np.array([t, s]), "mock") for t, s in keys("dev")]
    monkeypatch.setitem(GRID_SHA256, "dev", grid_digest(jobs))
    open_run(
        run_dir,
        dict(
            split="dev",
            methods=list(METHODS),
            grid_sha256=grid_digest(jobs),
            libero=LIBERO_REV,
            weights=PINS["revision"],
            sources=source_hashes(),
        ),
    )
    base, _ = run(World(goal=4), policy, "greedy")
    command = action_grid(PINS["action"])[:, 31800 - FIRST_ID].tolist()
    command[-1] = -1.0 if command[-1] > 0.5 else 1.0
    for frame in base["trace"]:
        frame["action"] = command
    for t, s in keys("dev"):
        folder = run_dir / f"t{t:02d}-s{s:02d}"
        folder.mkdir()
        ident = metadata("dev", t, s, np.array([t, s]), "mock")
        for method in METHODS:
            save_result(folder / f"{method}.json.gz", ident, base if method == "greedy" else shared(method, base))
    report = publish(run_dir, tmp_path / "release")
    assert check(tmp_path / "release", "dev") == report
    assert report["triggered"] == 0 and report["executed_calls"]["mass"] == 0
    assert report["comparisons"]["mass_vs_greedy"]["delta_pp"] == 0.0
    assert report["comparisons"]["mass_vs_greedy"]["leave_one_task_out_pp"] == [0.0, 0.0]
    text = "\n".join(table(report))
    assert "100 paired starts" in text and text.count("100.00%") == len(METHODS)
    assert "Directional mass" in text and "exact paired p = 1" in text
    dest = tmp_path / "release"
    replay = pack(run_dir, dest, "dev")
    assert replay == verify(dest / "dev.zip", dest, "dev")
    assert replay["branch_records"] == 500
    assert replay["generations"] == 400
    assert replay["first_alarm_frames"] == 0
    with pytest.raises(FileExistsError):
        pack(run_dir, dest, "dev")
    monkeypatch.setitem(GRID_SHA256, "dev", "wrong")
    with pytest.raises(ValueError, match="canonical states"):
        publish(run_dir, tmp_path / "other")
    p = tmp_path / "release/dev.csv"
    p.write_text(p.read_text() + "\n")
    with pytest.raises(ValueError):
        check(tmp_path / "release", "dev")


def test_command_check_catches_reversed_gripper_and_wrong_bin():
    from vla_stall.decoder import FIRST_ID, action_grid
    from vla_stall.libero import PINS
    from vla_stall.score import verify_commands

    grid = action_grid(PINS["action"])
    act = grid[:, 0].tolist()
    act[-1] = -1.0
    row = {"action": act, "tokens": [FIRST_ID] * 7}
    verify_commands([row], grid)
    with pytest.raises(ValueError, match="command"):
        verify_commands([dict(row, action=[*act[:6], 1.0])], grid)
    with pytest.raises(ValueError, match="command"):
        verify_commands([dict(row, tokens=[FIRST_ID + 2, *row["tokens"][1:]])], grid)
