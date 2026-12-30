"""Build the bundled example from saved scores and the small images. Uses development data only.

usage: python bench/make_example.py small.zip
"""

import gzip
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from evaluate import load
from PIL import Image

OUT = Path(__file__).parents[1] / "src/staleline/example"
OBJECT, DETECTOR, CHANGE = "pcb1", "wide-resnet50", "darker"


def pack(name, data):
    (OUT / name).write_bytes(gzip.compress(json.dumps(data).encode(), mtime=0))


def main():
    OUT.mkdir(exist_ok=True)
    s, rng = load(), np.random.default_rng(3)
    short = lambda values: [round(float(v), 5) for v in values]

    def stream(before, before_bad, after, after_bad, share, n):
        first = [(v, 0) for v in rng.permutation(before)[:98]] + [(v, 1) for v in rng.permutation(before_bad)[:2]]
        k = round(n * share)
        after, after_bad = rng.permutation(after), rng.permutation(after_bad)
        second = [(v, 0) for v in after[: n - k]] + [(v, 1) for v in after_bad[:k]]
        parts = [[p[i] for i in rng.permutation(len(p))] for p in (first, second)]
        return dict(change=100, stream=[[round(float(v), 5), b] for p in parts for v, b in p], known=short(after_bad[k : k + 10]))

    get = lambda obj, change, label: s["visa", obj, DETECTOR, change, label]
    normal = get(OBJECT, "none", "normal")
    names = rng.permutation(normal.index)
    ref, before, after = names[:100], names[100:220], names[220:]
    bad = get(OBJECT, "none", "defect")
    net = lambda change, label: s["network", "device 1", "isolation-forest", change, label].to_numpy()
    traffic = rng.permutation(net("none", "normal"))
    out = {
        "light": dict(title="Camera: the light gets darker", reference=short(normal[ref]),
            **stream(normal[before], bad, get(OBJECT, CHANGE, "normal")[after], get(OBJECT, CHANGE, "defect"), 0.03, 150)),
        "attack": dict(title="Network: same device, an attack begins", reference=short(traffic[:300]),
            **stream(traffic[300:500], net("none", "defect"), traffic[500:], net("none", "defect"), 0.4, 100)),
        "device": dict(title="Network: a new device is connected", reference=short(traffic[:300]),
            **stream(traffic[300:500], net("none", "defect"), net("device 3", "normal"), net("device 3", "defect"), 0.03, 150)),
    }
    pack("streams.json.gz", out)
    with zipfile.ZipFile(sys.argv[1]) as z, zipfile.ZipFile(OUT / "camera.zip", "w") as target:
        scores = {}
        for label in ("normal", "defect"):
            a, b = get(OBJECT, "none", label), get(OBJECT, CHANGE, label)
            have = {n.split("/")[-1][:-4]: n for n in z.namelist() if n.startswith(f"{OBJECT}/{label}/")}
            scores[label] = {}
            for name in sorted(set(have) & set(a.index)):
                scores[label][f"{label}-{name}"] = {"none": round(float(a[name]), 5), CHANGE: round(float(b[name]), 5)}
                buffer = io.BytesIO()
                Image.open(io.BytesIO(z.read(have[name]))).save(buffer, "JPEG", quality=75)
                target.writestr(zipfile.ZipInfo(f"{label}-{name}.jpg"), buffer.getvalue())
        used = {n.split("-", 1)[1] for n in scores["normal"]}
        reference = [v for n, v in a_items(s, used)]
        pack("camera.json.gz", dict(change=CHANGE, reference=short(reference), scores=scores,
            threshold=round(float(np.quantile(reference, 0.95, method="higher")), 5)))


def a_items(scores, used):
    """Normal images that are not shown on the page set its threshold."""
    return [(n, v) for n, v in scores["visa", OBJECT, DETECTOR, "none", "normal"].items() if n not in used]


main()
