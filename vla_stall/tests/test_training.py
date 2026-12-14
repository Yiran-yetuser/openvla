import json
from xml.etree import ElementTree

import pytest

from vla_stall.curve import svg
from vla_stall.score import RESULTS
from vla_stall.training import save_schedule, summarize, verify


def test_actual_history_and_checkpoint_control_flow():
    info = verify()
    assert info["effective_batch"] == 16 and info["optimizer_sample_slots"] == 56000
    assert info["backward_passes"] == 28001 and info["save_messages"] == 49
    assert info["log_points"] == 351 and [b["count"] for b in info["windows"]] == [50] * 7
    assert info["windows"][-1]["action_accuracy"] == pytest.approx(0.36696429)
    assert info["last_point"]["action_accuracy"] > info["windows"][-1]["action_accuracy"]
    assert save_schedule(4, 3, 2) == dict(optimizer_steps=4, backward_passes=13, save_messages={"2": 3, "4": 1})
    # For accumulation=1, the historical >= stop index would include one extra update.
    assert save_schedule(4, 1, 2)["optimizer_steps"] == 5
    with pytest.raises(ValueError):
        save_schedule(4, 0, 1)


def test_dropped_point_and_rewritten_save_count_are_detected():
    raw = json.loads((RESULTS / "training.json").read_text())
    raw["save_messages"]["500"] = 1
    with pytest.raises(ValueError, match="checkpoint"):
        summarize(raw)
    raw["readings"].pop(1)
    with pytest.raises(ValueError, match="missing"):
        summarize(raw)


def test_plot_matches_every_saved_point():
    assert svg() == (RESULTS / "training.svg").read_text()
    root = ElementTree.fromstring(svg())
    lines = root.findall(".//{http://www.w3.org/2000/svg}polyline")
    assert len(lines) == 2
    assert all(len(line.attrib["points"].split()) == 351 for line in lines)
