"""Check the two promises of staleline where the truth is known exactly: normal scores from a standard normal law.

1. Without a change, a false warning comes at most once in `quiet` items on average.
2. A new threshold has a false-alarm rate above `limit` in at most 5% of cases.

Writes bench/results/simulation.json.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import norm

from staleline import Monitor

SEP = 4  # defects score this much higher


def stream(rng, n, defects, move, wide):
    bad = rng.random(n) < defects
    return move + wide * (rng.normal(size=n) + SEP * bad), bad


def quiet(seed):
    """Items and false warnings in 10,000 items with 2% defects and a reference of 300."""
    rng = np.random.default_rng(seed)
    m = Monitor(rng.normal(size=300), float(norm.isf(0.05)))
    warnings, items = 0, 0
    for v in stream(rng, 10_000, 0.02, 0, 1)[0]:
        items += 1
        m.update(v)
        if m.episode:
            warnings += 1
            m = Monitor(rng.normal(size=300), float(norm.isf(0.05)))
    return items, warnings


def repair(job):
    """The true false-alarm rate of the first new threshold after a change, and the checks it cost."""
    name, (defects, move, wide), seed = job
    rng = np.random.default_rng([seed, len(name)])
    m = Monitor(rng.normal(size=300), seed=seed)
    x, bad = stream(rng, 400, defects, move, wide)
    for i, v in enumerate(x):
        m.update(v, str(i))
        while m.episode and (ids := m.status().check):
            for k in ids:
                m.check(k, bool(bad[int(k)]))
        if m.episode and m.episode.phase == "setting" and m.episode.window:
            p = m.recalibrate()
            return name, p.action, norm.sf((p.threshold - move) / wide) if p.threshold is not None else None, p.checks
    return name, "none", None, 0


CASES = {"up": (0.02, 2, 1), "down": (0.02, -2, 1), "wider": (0.02, 0, 2.5), "up, 20% defects": (0.2, 2, 1)}

if __name__ == "__main__":
    with ProcessPoolExecutor(8) as pool:
        q = np.array(list(pool.map(quiet, range(48), chunksize=2)))
        jobs = [(n, c, s) for n, c in CASES.items() for s in range(600)]
        r = list(pool.map(repair, jobs, chunksize=50))
    out = {"quiet_items": int(q[:, 0].sum()), "false_warnings": int(q[:, 1].sum())}
    for name in CASES:
        rows = [x for x in r if x[0] == name]
        rates = np.array([x[2] for x in rows if x[1] == "apply"])
        checks = [x[3] for x in rows if x[1] == "apply"]
        out[name] = {"runs": len(rows), "new_thresholds": len(rates), "mean_false_alarms": round(float(rates.mean()), 4),
            "above_limit": round(float(np.mean(rates > 0.10)), 4), "median_checks": float(np.median(checks))}
    path = Path(__file__).parent / "results/simulation.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(path.read_text())
