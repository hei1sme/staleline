"""Score N-BaIoT network traffic with one isolation forest per device.

usage: python bench/network_scores.py FOLDER, where FOLDER holds 1.benign.csv.zip ... 9.gafgyt.scan.csv.zip

The forest of a device sees only the first third of its normal traffic. Later traffic, traffic of other devices and
attacks are scored with it. Two outputs in bench/results: network_scores.csv.gz (random rows) and
network_time.csv.gz (normal traffic of the same device in its real order, every tenth row).
"""

import csv
import gzip
import io
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

OUT = Path(__file__).parent / "results"
GROUPS = ((1, 2, 3, 4), (5, 6, 7, 8, 9))  # development, held out
NORMALS, ATTACKS, TIMED = 1500, 400, 2500


def load(folder, device, kind):
    values = pd.read_csv(Path(folder) / f"{device}.{kind}.csv.zip", dtype=np.float32).to_numpy()
    return np.sign(values) * np.log1p(np.abs(values))  # the statistics span many orders of magnitude


def one(args):
    folder, device = args
    rng = np.random.default_rng(device)
    normal = {device: load(folder, device, "benign")}
    third = len(normal[device]) // 3
    fit = normal[device][rng.choice(third, min(third, 10_000), replace=False)]
    forest = IsolationForest(n_estimators=100, max_samples=256, random_state=0).fit(fit)
    rows = []
    for other in next(g for g in GROUPS if device in g):
        if other not in normal:
            normal[other] = load(folder, other, "benign")
        attack = load(folder, other, "gafgyt.scan")
        for label, data, first, n in (("normal", normal[other], len(normal[other]) // 3, NORMALS), ("defect", attack, 0, ATTACKS)):
            pick = np.sort(first + rng.choice(len(data) - first, min(n, len(data) - first), replace=False))
            change = "none" if other == device else f"device {other}"
            scores = -forest.score_samples(data[pick])
            rows += [("network", f"device {device}", change, label, i, "isolation-forest", f"{s:.6g}") for i, s in zip(pick, scores)]
    later = np.arange(third, len(normal[device]), 10)[:TIMED]
    timed = [(f"device {device}", i, f"{s:.6g}") for i, s in zip(later, -forest.score_samples(normal[device][later]))]
    return rows, timed


def save(name, head, rows):
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(head)
    writer.writerows(rows)
    with gzip.GzipFile(OUT / name, "wb", mtime=0) as f:
        f.write(text.getvalue().encode())


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        parts = list(pool.map(one, [(sys.argv[1], d) for g in GROUPS for d in g]))
    save("network_scores.csv.gz", ["data", "object", "change", "label", "image", "detector", "score"], [r for p, _ in parts for r in p])
    save("network_time.csv.gz", ["object", "row", "score"], [r for _, p in parts for r in p])
