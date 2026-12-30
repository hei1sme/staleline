import numpy as np
import pytest
from scipy.stats import binom

from staleline.stats import RateAlarm, allowed_above, normals_needed, rate_high, rate_low


def test_normals_needed_matches_the_classic_table():
    assert normals_needed(0.05, 0.95) == 59
    assert normals_needed(0.10, 0.95) == 29


def test_rate_bounds_hold_their_promise():
    n, p = 40, 0.3
    hits = np.arange(n + 1)
    weight = binom.pmf(hits, n, p)
    assert weight[[rate_low(int(h), n, 0.05) > p for h in hits]].sum() <= 0.05
    assert weight[[rate_high(int(h), n, 0.05) < p for h in hits]].sum() <= 0.05


@pytest.mark.parametrize("n", [29, 40, 60, 100, 300])
def test_a_new_threshold_rarely_breaks_the_limit(n):
    k = allowed_above(n, 0.10, 0.95, 0.05)
    assert binom.cdf(k, n, 0.10) <= 0.05
    assert k == 0 or (k + 1) / (n + 1) <= 0.05


def test_too_few_normals_give_no_threshold():
    assert allowed_above(28, 0.10, 0.95, 0.05) is None
    assert allowed_above(0, 0.10, 0.95, 0.05) is None


def test_the_limit_holds_in_simulation():
    rng = np.random.default_rng(0)
    k = allowed_above(60, 0.10, 0.95, 0.05)
    third = np.sort(rng.random((20_000, 60)), axis=1)[:, -1 - k]
    assert np.mean(1 - third > 0.10) <= 0.05


def test_false_warnings_are_as_rare_as_promised():
    rng = np.random.default_rng(1)
    bar, waits = 200, []
    for _ in range(150):
        alarm = RateAlarm(0.12, (0.2, 0.35, 0.6, 0.9), bar)
        while not alarm.update(rng.random() < 0.12):
            pass
        waits.append(alarm.n)
    assert np.mean(waits) > bar


def test_a_real_rise_is_found_quickly_and_dated():
    rng = np.random.default_rng(2)
    alarm = RateAlarm(0.12, (0.2, 0.35, 0.6, 0.9), 30_000)
    for _ in range(200):
        assert not alarm.update(rng.random() < 0.05)
    while not alarm.update(rng.random() < 0.9):
        pass
    assert alarm.n < 230
    assert 190 <= alarm.start <= 215
