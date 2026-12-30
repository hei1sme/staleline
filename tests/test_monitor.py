import numpy as np
import pytest
from helpers import answer, stream

from staleline import BROKEN, OK, UNSURE, Monitor


def play(seed, after, before=200, **settings):
    """Run a stream, answer all questions truly, and apply what is proposed."""
    rng = np.random.default_rng(seed)
    m = Monitor(rng.normal(size=300), **settings)
    a, bad_a = stream(rng, before)
    b, bad_b = stream(rng, **after)
    truth = {str(i): t for i, t in enumerate([*bad_a, *bad_b])}
    seen, proposals = set(), []
    for x in [*a, *b]:
        seen.add(m.update(x).verdict)
        if m.episode:
            seen.add(m.status().verdict)
            answer(m, truth)
        if m.episode and m.episode.phase == "setting":
            p = m.recalibrate()
            if p.action != "wait":
                proposals.append(p)
            if p.action == "apply":
                m.apply()
            elif p.action == "refuse":
                break
    return m, seen, proposals


def false_alarms(threshold, move=0.0, wide=1.0):
    x, _ = stream(np.random.default_rng(99), 50_000, 0, move, wide)
    return np.mean(x > threshold)


def test_quiet_stream_becomes_ok_and_stays_quiet():
    m, seen, proposals = play(0, dict(n=400))
    assert m.status().verdict == OK
    assert BROKEN not in seen and not proposals and m.episode is None


def test_a_new_monitor_does_not_claim_that_all_is_well():
    m = Monitor(np.random.default_rng(0).normal(size=100))
    assert m.update(0.0).verdict == UNSURE


@pytest.mark.parametrize("seed", range(5))
def test_shift_is_noticed_and_repaired_with_few_checks(seed):
    after = dict(n=200, move=2.5)
    m, seen, proposals = play(seed, after)
    assert BROKEN in seen
    p = proposals[0]
    assert p.action == "apply" and p.checks <= 15 and p.miss_range is None
    assert false_alarms(p.threshold, 2.5) < 0.10


@pytest.mark.parametrize("seed", range(5))
def test_more_defects_do_not_move_the_threshold(seed):
    m, seen, proposals = play(seed, dict(n=200, defects=0.4))
    start = Monitor(np.random.default_rng(seed).normal(size=300)).threshold
    assert m.threshold == start and not proposals and BROKEN not in seen
    assert m.holding and "Real defects" in m.status().reason


def test_a_drop_of_the_scores_is_noticed():
    m, seen, proposals = play(3, dict(n=200, move=-2.5))
    assert proposals[0].action == "apply" and proposals[0].threshold < 0.5
    assert false_alarms(proposals[0].threshold, -2.5) < 0.10


def test_nothing_moves_without_a_warning():
    m = Monitor(np.random.default_rng(0).normal(size=100))
    assert m.recalibrate().action == "refuse"
    with pytest.raises(ValueError):
        m.apply()


def broken(seed=0):
    """A monitor that has a filled window after a shift; every answer is true."""
    rng = np.random.default_rng(seed)
    m = Monitor(rng.normal(size=300))
    x, bad = stream(rng, 90, 0.02, 3)
    truth = {str(i): b for i, b in enumerate(bad)}
    for v in x:
        m.update(v)
        if m.episode:
            answer(m, truth)
    return m


def test_refuses_when_the_detector_no_longer_finds_defects():
    m = broken()
    m.challenge([2.0] * 10)  # known defects now score like normal items
    p = m.recalibrate()
    assert p.action == "refuse" and "10 of 10" in p.reason and p.miss_range[0] > 0.5
    before = m.threshold
    with pytest.raises(ValueError):
        m.apply()
    assert m.threshold == before and m.status().verdict == BROKEN


def test_known_defects_that_are_still_found_allow_a_new_threshold():
    m = broken()
    m.challenge([9.0] * 10)
    p = m.recalibrate()
    assert p.action == "apply" and p.miss_range[0] == 0 and p.miss_range[1] < 0.3


def test_refuses_when_most_items_are_defects():
    m, _, proposals = play(1, dict(n=300, defects=0.8, move=2.5))
    assert proposals and proposals[-1].action == "refuse"


def test_only_requested_items_can_be_checked_and_only_once():
    rng = np.random.default_rng(0)
    m = Monitor(rng.normal(size=100))
    with pytest.raises(ValueError):
        m.check("0", True)
    for v in rng.normal(3, 1, size=40):
        m.update(v)
    first = m.status().check[0]
    m.check(first, False)
    with pytest.raises(ValueError):
        m.check(first, True)


def test_status_does_not_change_the_request():
    rng = np.random.default_rng(0)
    m = Monitor(rng.normal(size=100))
    for v in rng.normal(3, 1, size=15):
        m.update(v)
    assert m.status() == m.status() and m.status().check


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_bad_scores_are_rejected(bad):
    m = Monitor(np.arange(30.0))
    with pytest.raises(ValueError):
        m.update(bad)
    with pytest.raises(ValueError):
        Monitor([bad] * 30)
    assert m.seen == 0


def test_settings_that_cannot_work_are_rejected():
    for settings in (dict(window=20), dict(target=0.2), dict(limit=0), dict(expected_defects=0.6)):
        with pytest.raises(ValueError):
            Monitor(np.arange(30.0), **settings)
    with pytest.raises(ValueError):
        Monitor([1.0, 2.0])


def test_long_streams_forget_old_items():
    rng = np.random.default_rng(0)
    m = Monitor(rng.normal(size=300))
    for v in rng.normal(size=5200):
        m.update(v)
    assert len(m._scores) == 5000 and m.seen == 5200


def test_equal_scores_do_not_break_the_threshold():
    m = Monitor([0.0] * 50)
    for _ in range(200):
        assert m.update(0.0).alarm is False
    assert m.episode is None
