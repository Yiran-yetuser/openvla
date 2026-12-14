from copy import deepcopy

import pytest

from vla_stall import commands
from vla_stall.controller import Controller, controller_sources, rollout, summary
from vla_stall.rollout import run
from vla_stall.tests.test_commands import MovingView
from vla_stall.tests.test_once import scripted
from vla_stall.tests.test_rollout import World


def test_standalone_fresh_images_match_an_actual_fork_in_the_test_world():
    greedy, _ = run(World(), scripted(None, 0.1), "greedy")
    mass, _ = run(World(), scripted(None, 0.1), "mass", greedy)
    c = Controller(scripted(None, 0.1))
    c.reset("pick the bowl")
    live, images = rollout(c, World())
    assert len(images) == len(live["trace"]) == 21 and summary(live) == summary(mass)
    assert c.policy.instruction == "pick the bowl"
    assert summary(live)["edits"][0]["axis"] == "X"
    c.reset("place elsewhere")
    assert c.policy.instruction == "place elsewhere" and not c.gate.count
    assert c.step(images[0])["score"] is None
    corrupt = deepcopy(live)
    corrupt["trace"][5]["tokens"][0] += 1
    assert summary(corrupt) != summary(live)


def test_command_controller_observes_own_past_actions_and_has_one_call_per_step():
    expected = commands.run(MovingView(goal=999), scripted(None, -0.45))
    calls = []

    def predictor(image, method, pulse):
        calls.append((method, pulse))
        return scripted(None, -0.45)(image, method, pulse)

    c = Controller(predictor, signal="command")
    c.reset("unseen")
    trial, _ = rollout(c, MovingView(goal=999))
    assert summary(trial) == summary(expected)
    assert len(calls) == trial["steps"] == 220
    assert len(c.history) == 20
    assert len(summary(trial)["edits"]) == 9
    assert all(len(r["action"]) == 3 for r in c.history)
    c.reset("another")
    assert not c.history


def test_single_policy_cannot_silently_continue_after_exception():
    with pytest.raises(ValueError):
        Controller(None, signal="invalid")

    def failed(*args):
        raise ValueError("interrupted")

    c = Controller(failed)
    image, _ = World().observe()
    with pytest.raises(RuntimeError, match="reset"):
        c.step(image)
    with pytest.raises(ValueError, match="empty"):
        c.reset(" ")
    c.reset("test")
    with pytest.raises(ValueError, match="interrupted"):
        c.step(image)
    with pytest.raises(RuntimeError, match="reset"):
        c.step(image)


def test_standalone_mask_delegates_to_original_decoder_only_when_triggered():
    image, _ = World().observe()
    seen = []

    def predictor(img, method, pulse):
        seen.append((method, pulse))
        return scripted(None, 0.1)(img, "mass", pulse)

    c = Controller(predictor, decoder="mask")
    c.reset("bowl")
    for _ in range(21):
        c.step(image)
    assert seen == [("mask", 0)] * 20 + [("mask", 1)]
    with pytest.raises(ValueError, match="decoder"):
        Controller(predictor, decoder="unknown")


def test_episode_provenance_uses_source_for_each_active_component():
    assert controller_sources("reference", "rgb").keys() == {"controller.py"}
    full = controller_sources("graph", "command")
    assert full.keys() == {"graph.py", "controller.py", "commands.py"}
    assert all(len(v) == 64 for v in full.values())
    with pytest.raises(ValueError, match="standalone"):
        controller_sources("other", "rgb")


def test_standalone_verifier_checks_real_reference_data_and_rejects_mislabeled_inputs(tmp_path):
    import gzip
    import hashlib
    import json
    from zipfile import Path as ZipPath
    from zipfile import ZipFile

    from vla_stall.controller import verify
    from vla_stall.score import RESULTS

    # Exercise only the offline verifier using a small fixture built from an existing arm.
    with ZipFile(RESULTS / "dev.zip") as main:
        payload = json.loads(gzip.decompress(main.read("t02-s00/mass.json.gz")))
        setup = json.loads(main.read("manifest.json"))
    dummy = b"mock movie bytes"
    trial = payload["result"]
    trial.update(
        signal="rgb",
        engine="reference",
        decoder="mass",
        movie_sha256=hashlib.sha256(dummy).hexdigest(),
        setup=setup,
        controller_sources=controller_sources("reference", "rgb"),
    )
    expected = ("reference", "rgb", "mass", 2, 0)
    with ZipFile(tmp_path / "fixture.zip", "w") as archive:
        archive.writestr("demo/episode.json.gz", gzip.compress(json.dumps(payload).encode()))
        archive.writestr("demo/episode.mp4", dummy)
    with ZipFile(tmp_path / "fixture.zip") as archive:
        root = ZipPath(archive) / "demo"
        assert verify(root, RESULTS, expected) == summary(trial)
        with pytest.raises(ValueError, match="example"):
            verify(root, RESULTS, ("graph", "rgb", "mass", 2, 0))
    (tmp_path / "episode.mp4").write_bytes(dummy)
    trial["setup"]["seed"] += 1
    (tmp_path / "episode.json.gz").write_bytes(gzip.compress(json.dumps(payload).encode()))
    with pytest.raises(ValueError, match="evidence"):
        verify(tmp_path, RESULTS)
