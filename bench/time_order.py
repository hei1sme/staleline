"""Feed normal network traffic in its real time order. Nothing is attacked, so every warning is about normal items.

The first 300 rows of a device are the reference, the next rows the stream. A warning is `right` if the threshold
raises an alarm on more than 10% of the 200 rows that follow it. Writes bench/results/time_order.csv.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from evaluate import martingale
from policies import quantile

from staleline import Monitor

RESULTS = Path(__file__).parent / "results"
table = pd.read_csv(RESULTS / "network_time.csv.gz")
rows = []
for device, group in table.groupby("object"):
    for order in ("time", "shuffled"):
        x = group.score.to_numpy()
        if order == "shuffled":
            x = np.random.default_rng(0).permutation(x)
        reference, stream = x[:300], x[300:]
        threshold, m = quantile(reference), Monitor(x[:300])
        alarms = stream > threshold
        at = next((i for i, v in enumerate(stream) if m.update(v).verdict and m.episode), None)
        bet = martingale(reference, stream, 0)
        later = alarms[at + 1 : at + 201] if at is not None else []
        rows.append(dict(device=device, order=order, items=len(stream), alarm_rate=alarms.mean(), warned_at=at,
            alarm_rate_after_warning=np.mean(later) if len(later) else np.nan, martingale_at=bet,
            verdict=m.status().verdict))
out = pd.DataFrame(rows).round(4)
out.to_csv(RESULTS / "time_order.csv", index=False)
print(out.to_string())
