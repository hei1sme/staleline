"""A stream with known truth: normal scores around 0, defects around 5."""



def stream(rng, n, defects=0.02, move=0.0, wide=1.0):
    bad = rng.random(n) < defects
    return move + wide * (rng.normal(size=n) + 5 * bad), bad


def answer(monitor, truth):
    """Check everything the monitor asks for."""
    while ids := monitor.status().check:
        for i in ids:
            monitor.check(i, bool(truth[i]))
