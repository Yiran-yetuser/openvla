import numpy as np

from vla_stall.sensors import evaluate, fit, streams


def test_alarm_at_t_cannot_read_command_t_or_any_future_action():
    a = [dict(score=None if i < 20 else 0.12, action=[0.5, 0.0, 0.0]) for i in range(23)]
    b = [dict(f) for f in a]
    b[20]["action"] = [0.0, 0.0, 0.0]
    x, y = streams(a), streams(b)
    for name in x:
        assert np.array_equal(x[name][:21], y[name][:21])
    assert x["command"][20] == -0.5
    assert x["command"][21] != y["command"][21]


def test_calibration_uses_only_successes_and_retains_ties():
    dev = [
        (True, dict(rgb=[-0.1], command=[-0.01], clock=[1]), 0.2),
        (True, dict(rgb=[-0.3], command=[-0.02], clock=[1]), None),
        (True, dict(rgb=[-0.4], command=[-0.03], clock=[1]), None),
    ]
    failed = [(False, dict(rgb=[-0.7], command=[-0.001], clock=[5]), None)]
    frozen = fit(dev)
    assert frozen == dict(rgb=-0.3, command=-0.02, clock=1.0)
    assert fit(dev + failed) == frozen
    table = evaluate(dev + failed, frozen)
    assert table["methods"]["clock"]["alarms_on_success"] == 0
    assert table["overlap"]["success"]["both"] == 1
    assert table["overlap"]["failure"]["command_only"] == 1
    assert table["first_rgb_alarm_max_eef_excursion_mm"]["median"] == 0.2


def test_identical_success_rates_can_hide_opposing_flips():
    from vla_stall.sensors import historical_agreement

    history = {
        ("official", 0, 10): (True, np.zeros((21, 3))),
        ("official", 0, 11): (False, np.ones((21, 3))),
    }
    ledger = [dict(task=0, state=10, greedy=0, first=20), dict(task=0, state=11, greedy=1, first=-1)]
    result = historical_agreement(history, ledger)
    assert result["success"] == dict(both=0, archived_only=1, fresh_only=1, neither=0)
    assert result["rgb_alert"] == dict(both=1, archived_only=0, fresh_only=0, neither=1)
