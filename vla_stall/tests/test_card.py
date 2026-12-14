import csv
from io import StringIO

import pytest

from vla_stall.card import add_control, controls, episodes, explain, task_table, write_csv
from vla_stall.score import RESULTS


def test_release_example_uses_logged_values_no_inference():
    rows = episodes(RESULTS, "dev")
    case = next(r for r in rows if r["task"] == 2 and r["state"] == 0)
    text = "\n".join(explain(RESULTS, "dev", case))
    assert "t02-s00" in text and "t=20, X" in text and "P(+)=16.1596%" in text
    assert "0.289541" in text and "-0.00299 -> +0.07621" in text
    assert controls(rows)["single"]["intervention"] == 80
    buf = StringIO()
    write_csv([case], buf)
    entries = {r["strategy"]: r for r in csv.DictReader(StringIO(buf.getvalue()))}
    assert entries["mass"]["delta"] == "1" and entries["mass"]["calls"] == "109"
    assert entries["greedy"]["delta"] == "0" and entries["greedy"]["first_alarm"] == "20"
    assert entries["reverse"]["steps"] == "146" and entries["single"]["direct_edits"] == "1"


def test_supplement_cannot_silently_drop_or_duplicate_an_alarm():
    row = dict(task=0, state=0, first=20)
    with pytest.raises(ValueError, match="alarm mismatch"):
        add_control([row], dict(summary=dict(alarmed=0), triggered=[]), ("single", "reverse"))
    with pytest.raises(ValueError, match="duplicate"):
        add_control([row], dict(summary=dict(alarmed=2), triggered=[row, row]), ("command",))


def test_task_table_keeps_losses_even_if_net_improves():
    rows = [
        dict(task=0, state=0, first=20, greedy=1, mass=0),
        dict(task=0, state=1, first=20, greedy=0, mass=1),
        dict(task=1, state=0, first=30, greedy=0, mass=1),
        dict(task=1, state=1, first=-1, greedy=1, mass=1),
    ]
    _, names, first, second, all_tasks = list(task_table(rows))
    assert names.split() == ["task", "n", "greedy", "mass", "RGB", "won", "lost"]
    assert first.split() == "0 2 1 1 2 1 1".split()
    assert second.split() == "1 2 1 2 1 1 0".split()
    assert all_tasks.split() == "all 4 2 3 3 2 1".split()
