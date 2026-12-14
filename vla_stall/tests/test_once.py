from copy import deepcopy

import numpy as np
import pytest

from vla_stall.decoder import FIRST_ID, AxisDecoder, action_grid
from vla_stall.libero import PINS
from vla_stall.once import OncePolicy, SignedEdit, changed, inspect, signed_pair
from vla_stall.probe import summarize
from vla_stall.rollout import run
from vla_stall.tests.test_rollout import World

GRID = action_grid(PINS["action"])


class Scores:
    shape = (1, 32064)

    def new_full(self, shape, fill):
        return np.full(shape, fill)


def test_opposite_along_matching_axis_with_one_bin_tolerance():
    for axis, target in [(0, 0.07), (1, -0.19), (2, 0.1)]:
        col = int(np.argmin(abs(GRID[axis] - target)))
        p = signed_pair(GRID, dict(axis=axis, selected=FIRST_ID + col))
        assert p["axis"] == axis
        assert p["single_value"] * p["reverse_value"] < 0
        assert 0 <= p["mismatch_bins"] <= 1.0
        assert p["single"] != p["reverse"]
    assert signed_pair(GRID, dict(axis=0, selected=FIRST_ID)) is None
    with pytest.raises(ValueError):
        signed_pair(GRID, dict(axis=4, selected=FIRST_ID))


def scripted(variant, size):
    def act(rgb, method, pulse):
        cols = np.argmin(abs(GRID), axis=1)
        cols[-1] = 0
        evidence = []
        if method == "mass" and pulse and not act.consumed:
            decoder = AxisDecoder(PINS["action"], "mass")
            p = np.zeros(256, dtype=np.float32)
            p[cols[0]], p[np.argmin(abs(GRID[0] - size))] = 0.75, 0.25
            cols[0] = decoder.choose(0, p, cols[0])
            decoder.axis = 1
            evidence = decoder.evidence
            if variant:
                out = SignedEdit(decoder, variant)(None, Scores())
                if isinstance(out, np.ndarray):
                    cols[0] = out.argmax() - FIRST_ID
                act.consumed = True
        command = GRID[np.arange(7), cols].tolist()
        command[-1] = -1.0
        return dict(action=command, tokens=(cols + FIRST_ID).tolist(), intervention=evidence)

    act.consumed = False
    return act


@pytest.mark.parametrize("size, eligible", [(0.1, True), (0.92, False)])
def test_one_opportunity_then_unconditional_greedy(size, eligible):
    base, _ = run(World(), scripted(None, size), "greedy")
    original, _ = run(World(), scripted(None, size), "mass", base)
    single, _ = run(World(), scripted("single", size), "mass", base)
    reverse, _ = run(World(), scripted("reverse", size), "mass", base)
    a = inspect(base, original, single, "single")
    b = inspect(base, original, reverse, "reverse")
    assert a == b and a["step"] == 20 and bool(a["pair"]) == eligible
    assert reverse["steps"] == base["steps"] == 23
    assert single["steps"] == (21 if eligible else 23)
    assert changed(reverse["trace"][20]["intervention"]) is not None
    wrong = deepcopy(reverse)
    wrong["trace"][21]["intervention"] = reverse["trace"][20]["intervention"]
    with pytest.raises(ValueError, match="secondary proposal"):
        inspect(base, original, wrong, "reverse")
    if eligible:
        with pytest.raises(ValueError, match="signed token"):
            inspect(base, original, single, "reverse")


def test_budget_resets_and_invalid_variant_rejected():
    policy = OncePolicy.__new__(OncePolicy)
    policy.begin("instruction", "reverse")
    policy.consumed = True
    policy.begin("another", "single")
    assert not policy.consumed and policy.variant == "single"
    with pytest.raises(ValueError):
        policy.begin("test", "unknown")


def test_all_start_denominator_and_descriptive_early_late_groups():
    row = dict(
        first=-1,
        greedy=1,
        mass=1,
        single=1,
        reverse=1,
        step=-1,
        pair=None,
        single_calls=0,
        reverse_calls=0,
        single_steps=90,
        reverse_steps=90,
    )
    first = dict(
        row,
        first=20,
        greedy=0,
        reverse=0,
        step=21,
        pair={"mismatch_bins": 0.2},
        single_calls=50,
        reverse_calls=200,
        single_steps=70,
        reverse_steps=220,
    )
    late = dict(
        row,
        first=103,
        greedy=0,
        mass=0,
        single=0,
        reverse=0,
        step=110,
        pair=None,
        single_calls=117,
        reverse_calls=117,
        single_steps=220,
        reverse_steps=220,
    )
    result = summarize([row, row, first, late])
    assert result["starts"] == 4 and result["edited_per_arm"] == 1 and result["no_opposite_match"] == 1
    assert result["comparisons"]["all"]["single_vs_reverse"]["delta_pp"] == 25
    assert result["comparisons"]["early"]["single_vs_reverse"]["n"] == 1
    assert result["comparisons"]["later"]["single_vs_greedy"]["n"] == 1


def test_complete_signed_bundle_binds_the_reference_run(tmp_path, monkeypatch):
    from vla_stall import METHODS, card, evidence, probe, score
    from vla_stall.libero import LIBERO_REV
    from vla_stall.rollout import shared
    from vla_stall.study import GRID_SHA256, grid_digest, keys, metadata, open_run, save_result, source_hashes

    root, release, out = (tmp_path / f for f in ("study", "results", "probe"))
    jobs = [metadata("dev", t, s, np.array([t, s]), "test") for t, s in keys("dev")]
    monkeypatch.setitem(GRID_SHA256, "dev", grid_digest(jobs))
    manifest = dict(
        split="dev",
        methods=list(METHODS),
        grid_sha256=grid_digest(jobs),
        libero=LIBERO_REV,
        weights=PINS["revision"],
        sources=source_hashes(),
    )
    open_run(root, manifest)
    identity, _ = run(World(goal=1), scripted(None, 0.1), "greedy")
    greedy, _ = run(World(), scripted(None, 0.1), "greedy")
    for i, job in enumerate(jobs):
        folder = root / probe.case(job)
        folder.mkdir()
        base = greedy if i == 0 else identity
        save_result(folder / "greedy.json.gz", job, base)
        for method in METHODS[1:]:
            if i:
                alt = shared(method, base)
            else:

                def action(rgb, m, pulse):
                    return scripted(None, 0.1)(rgb, "mass" if m == "mask" else m, pulse)

                alt, _ = run(World(), action, method, base)
            save_result(folder / f"{method}.json.gz", job, alt)
    score.publish(root, release)
    evidence.pack(root, release, "dev")
    open_run(out, probe.spec(release, "dev"))
    folder = out / probe.case(jobs[0])
    folder.mkdir()
    for variant in probe.VARIANTS:
        signed, _ = run(World(), scripted(variant, 0.1), "mass", greedy)
        save_result(folder / f"{variant}.json.gz", dict(jobs[0], variant=variant), signed)
    table = probe.pack(out, release, "dev")
    assert table == probe.verify(release, "dev")
    joined = card.episodes(release, "dev")
    assert joined[0]["single_steps"] == 21 and joined[0]["reverse_steps"] == 23
    assert joined[1]["single_calls"] == 0 and joined[1]["reverse_steps"] == 1
    assert card.controls(joined)["reverse"] == table["comparisons"]["all"]["reverse_vs_greedy"]
    assert table["starts"] == 100 and table["alarmed"] == table["edited_per_arm"] == 1
    assert table["executed_calls"] == {"single": 1, "reverse": 3}
    with pytest.raises(FileExistsError):
        probe.pack(out, release, "dev")
