import numpy as np
import pytest

from vla_stall.replay import alarm, cusum, cutoff, summarize


def test_metadata_cannot_make_an_alarm_earlier():
    assert alarm([0, 1, 2], 1) == 2
    assert alarm([0, 1, 2, 3, 5], 1) == 2
    assert alarm([0, 1, 1], 1) is None
    assert alarm([0, 0], 0) is None
    with pytest.raises(ValueError):
        alarm([0, np.nan], 1)


def test_conservative_ties_and_known_budget():
    assert cutoff([1, 1, 2, 2, 3], 2) == 2
    assert cutoff([1, 1, 2, 2, 3], 0) == 3
    assert cutoff([2, 4, 3], 1) == 3


def test_cusum_has_no_lookahead():
    fit = np.arange(1, 20)
    assert np.allclose(cusum([-1, 1, 2, 19, 2], fit)[:3], cusum([-1, 1, 2], fit))
    assert cusum([-1, 1, 2], fit)[0] == 0


def test_budget_and_opportunity_cost():
    s = summarize([(True, 21, 20), (False, 220, 20), (True, 96, None), (False, 220, None)])
    assert s == dict(
        n=4,
        success=2,
        alarms_on_success=1,
        alarms_on_failure=1,
        total_calls=557,
        failure_calls_remaining=200,
        success_calls_remaining=1,
    )
    with pytest.raises(ValueError):
        summarize([(True, 21, 21)])
