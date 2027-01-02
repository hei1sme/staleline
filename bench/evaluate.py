"""Replay the saved scores as streams and measure every policy. Needs no GPU and no images.

usage: python bench/evaluate.py dev|test

Reads bench/results/*_scores.csv.gz and writes bench/results/runs_dev.csv.gz or runs_test.csv.gz: one line per run.
`docs/protocol.md` explains the design.
"""

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from policies import POLICIES, Staleline, quantile

from staleline.stats import allowed_above, normals_needed

RESULTS = Path(__file__).parent / "results"
SEEDS = 40
KNOWN = 10
DEV_OBJECTS = {"candle", "pcb1", "device 1", "device 2", "device 3", "device 4"}
DEV_PAIRS = {("device 1", "device 3"), ("device 3", "device 1"), ("device 2", "device 4"), ("device 4", "device 2")}


class StalelineRandom(Staleline):
    """The same first question, but the new threshold comes from a random sample instead of the highest scores."""

    def answer(self, truth, known_defects):
        m = self.monitor
        if self.done:
            return
        if m.episode is not None and m.episode.phase == "setting" and m.episode.window is not None:
            s, normals = m.settings, []
            need = normals_needed(s.limit, s.confidence)
            for key in self.rng.permutation(m.episode.window):
                self.checks += 1
                if not truth(key):
                    normals.append(m._scores[key])
                if len(normals) == need:
                    break
            if len(normals) == need:
                k = allowed_above(need, s.limit, s.confidence, s.target)
                self.threshold, self.outcome = sorted(normals)[-1 - k], "new threshold"
            else:
                self.outcome = "refused: too many defects"
            self.done = True
        elif m.episode is None or m.episode.phase == "asking":
            super().answer(truth, known_defects)


ALL = {**POLICIES, "staleline, random sample": StalelineRandom}


def load():
    files = [f for f in ("image_scores.csv.gz", "network_scores.csv.gz") if (RESULTS / f).exists()]
    table = pd.concat([pd.read_csv(RESULTS / f, dtype={"image": str}) for f in files])
    return {k: g.set_index("image").score for k, g in table.groupby(["data", "object", "detector", "change", "label"])}


def units(scores, part):
    """(data, object, detector, change) for the development or the held-out part."""
    out = []
    for data, obj, detector, change, label in scores:
        dev = obj in DEV_OBJECTS
        if label != "normal" or dev != (part == "dev") or change == "train":
            continue
        if data == "network" and dev and change != "none" and (obj, change) not in DEV_PAIRS:
            continue
        out.append((data, obj, detector, "none" if change == "test0" else change))
    return sorted(set(out))


def split(scores, unit, condition, rng):
    """Reference, stream before, stream after, known defects and audit. No item is in two parts, with one exception:
    without a change, a defect of the stream before can come again in the stream after."""
    data, obj, detector, change = unit
    get = lambda c, label: scores[data, obj, detector, c, label]
    same = condition in ("none", "burst")
    window = 60

    def deal(series, *sizes):
        order = rng.permutation(len(series))
        cuts = np.cumsum(sizes)
        if cuts[-1] > len(series):
            raise ValueError(f"{unit} {condition}: {cuts[-1]} items wanted, {len(series)} there")
        return [series.iloc[p] for p in np.split(order, cuts)[: len(sizes)]]

    if data == "robustad":
        window = 40
        reference = get("train", "normal").to_numpy()
        base, base_bad = get("test0", "normal"), get("test0", "defect")
        if same:
            before, after, audit = deal(base, 30, 60, 30)
            known, bad_audit, bad = deal(base_bad, KNOWN, 20, len(base_bad) - KNOWN - 20)
            before_bad = bad
        else:
            before = deal(base, 60)[0]
            new, new_bad = get(change, "normal"), get(change, "defect")
            stream = int(0.7 * len(new))
            after, audit = deal(new, stream, len(new) - stream)
            known, bad_audit, bad = deal(new_bad, KNOWN, len(new_bad) // 2, len(new_bad) - KNOWN - len(new_bad) // 2)
            before_bad = base_bad
    else:
        old, old_bad = get("none", "normal"), get("none", "defect")
        new = old if same else get(change, "normal")
        new_bad = old_bad if same else get(change, "defect")
        if data == "visa":  # the same images under the new condition, so split by image
            sizes, bad_sizes = (100, 60, 140, 100), (KNOWN, 50, len(old_bad) - KNOWN - 50)
            ref, before, after, audit = deal(old, *sizes)
            known, bad_audit, bad = deal(old_bad, *bad_sizes)
            after, audit = new[after.index], new[audit.index]
            before_bad = old_bad[bad.index]
            known, bad_audit, bad = (new_bad[x.index] for x in (known, bad_audit, bad))
        elif same:
            ref, before, after, audit = deal(old, 300, 150, 400, 500)
            known, bad_audit, bad = deal(old_bad, KNOWN, 150, 240)
            before_bad = bad
        else:
            ref, before = deal(old, 300, 150)
            after, audit = deal(new, 400, 500)
            known, bad_audit, bad = deal(new_bad, KNOWN, 150, 240)
            before_bad = old_bad
        reference = ref.to_numpy()

    def mix(normal, defects, share):
        """A stream in random order in which each item is a defect with the given probability."""
        n_bad = min(rng.binomial(len(normal), share), len(defects)) if share < 0.1 else 0
        if share >= 0.1:
            n_bad = min(len(defects), int(len(normal) * share / (1 - share)))
            normal = normal.iloc[: int(round(n_bad * (1 - share) / share))]
        values = np.concatenate([normal.to_numpy(), defects.to_numpy()[:n_bad]])
        truth = np.arange(len(values)) >= len(normal)
        order = rng.permutation(len(values))
        return values[order], truth[order]

    share = {"none": 0.02, "shift": 0.02, "burst": 0.4, "both": 0.3}[condition]
    first = mix(before, before_bad.iloc[rng.permutation(len(before_bad))[:5]], 0.02)
    second = mix(after, bad, share)
    return window, reference, first, second, known.to_numpy(), audit.to_numpy(), bad_audit.to_numpy()


def martingale(reference, values, seed):
    """First alarm of nonconform's simple jumper martingale, or None."""
    from nonconform.martingales import AlarmConfig, SimpleJumperMartingale
    from nonconform.monitoring import SequentialRankConformalizer

    ranks = SequentialRankConformalizer(seed=seed).prime_many(reference)
    bet = SimpleJumperMartingale(alarm_config=AlarmConfig(restarted_ville_threshold=10_000))
    for i, v in enumerate(values, 1):
        if "restarted_ville" in bet.update(ranks.update(v)).triggered_alarms:
            return i
    return None


def run(job):
    unit, condition, seeds = job
    rows = []
    for seed in seeds:
        rng = np.random.default_rng([seed, *map(ord, "|".join((*unit, condition)))])
        window, reference, a, b, known, normal, bad = split(SCORES, unit, condition, rng)
        values, truth = np.concatenate([a[0], b[0]]), np.concatenate([a[1], b[1]])
        start = len(a[0])
        rates = lambda t: (float(np.mean(normal > t)), float(np.mean(bad <= t)))
        old, best = rates(quantile(reference)), rates(quantile(normal))
        base = dict(zip(("data", "object", "detector", "change"), unit)) | dict(
            condition=condition, seed=seed, items_after=len(b[0]), old_fpr=old[0], old_fnr=old[1], best_fnr=best[1])
        jobs = [(name, make, {}) for name, make in ALL.items()]
        jobs += [(f"staleline, {w:.0%} wrong answers", Staleline, {"wrong": w}) for w in (0.05, 0.1)]
        for name, make, extra in jobs:
            p = make(reference, window, seed, **extra)
            clock = time.perf_counter()
            for i, v in enumerate(values):
                p.update(v, str(i))
                if name.startswith("staleline"):
                    p.answer(lambda k: truth[int(k)], known)
            spent = time.perf_counter() - clock
            fpr, fnr = rates(p.threshold)
            rows.append(base | dict(policy=name, fpr=fpr, fnr=fnr, outcome=p.outcome, checks=p.checks,
                warned=np.nan if p.warned_at is None else p.warned_at - start, ms_per_item=1000 * spent / len(values)))
        at = martingale(reference, values, seed)
        rows.append(base | dict(policy="martingale (nonconform)", fpr=old[0], fnr=old[1], outcome="kept", checks=0,
            warned=np.nan if at is None else at - start, ms_per_item=np.nan))
    return rows


def prepare():
    global SCORES
    SCORES = load()


if __name__ == "__main__":
    part = sys.argv[1]
    prepare()
    jobs = []
    for unit in units(SCORES, part):
        for condition in ("none", "burst") if unit[3] == "none" else ("shift", "both"):
            jobs += [(unit, condition, range(s, s + 10)) for s in range(0, SEEDS, 10)]
    clock = time.time()
    with ProcessPoolExecutor(12, initializer=prepare) as pool:
        table = pd.DataFrame([r for rows in pool.map(run, jobs) for r in rows])
    ms = table.pop("ms_per_item").groupby(table.policy).median()
    (RESULTS / f"time_{part}.json").write_text(ms.dropna().round(4).to_json(indent=1) + "\n")
    table.to_csv(RESULTS / f"runs_{part}.csv.gz", index=False, float_format="%.5g", compression={"method": "gzip", "mtime": 0})
    print(f"{len(table)} runs of {table.policy.nunique()} policies in {time.time() - clock:.0f} s")
