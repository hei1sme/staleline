"""Turn the saved runs into every number, table and figure of the README and the report.

usage: python bench/report.py

Texts live in docs/readme_text.md and docs/report_text.md. `{{name}}` is replaced by a number or a table.
"""

import json
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from staleline import Settings

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parents[1]
RESULTS = ROOT / "bench/results"
OURS = "staleline"
ROWS = {"visa": "VisA, synthetic changes", "robustad": "RobustAD, recorded changes", "network": "N-BaIoT, new device"}
ORDER = ["never", "schedule", "most recent", "drift test", "CTA, window 128", "CTA, window 32", OURS]


def load(part):
    t = pd.read_csv(RESULTS / f"runs_{part}.csv.gz")
    t["low"] = t.old_fpr > 0.10
    t["high"] = ~t.low & (t.old_fnr - t.best_fnr >= 0.05)
    t["unit"] = t.object + "|" + t.change + "|" + t.detector
    t["cluster"] = t.object + "|" + t.change
    t["applied"] = t.outcome == "new threshold"
    t["refused"] = t.outcome.str.startswith("refused")
    t["noticed"] = t.warned > 0
    return t


def interval(t, column, draws=2000):
    """95% interval of a mean: resample whole changes (object and condition), not single runs."""
    g = t.groupby("cluster")[column].agg(["sum", "count"]).to_numpy(float)
    pick = np.random.default_rng(0).integers(len(g), size=(draws, len(g)))
    means = g[pick, 0].sum(1) / g[pick, 1].sum(1)
    return np.quantile(means, [0.025, 0.975])


def pct(x, digits=1):
    return "none" if x is None or np.isnan(x) else f"{100 * x:.{digits}f}%"


def table(head, rows, left=1):
    marks = ["---"] * left + ["---:"] * (len(head) - left)
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in [head, marks, *rows])


def broken(t):
    return t[(t.condition == "shift") & t.low]


def policy_table(t, data):
    d = t[t.data == data]
    rows = []
    for p in ORDER:
        s, b = broken(d[d.policy == p]), d[(d.policy == p) & (d.condition == "burst")]
        rows.append([p if p != OURS else f"**{p}**", pct(s.fpr.mean()), pct(s.fnr.mean()), pct(b.fpr.mean()), pct(b.fnr.mean())])
    return table(["Policy", "False alarms after a change", "Misses after a change", "False alarms after more defects", "Misses after more defects"], rows)


def decision_table(t):
    rows = []
    for data, name in ROWS.items():
        s = broken(t[(t.data == data) & (t.policy == OURS)])
        for label, part in (("new threshold", s[s.applied]), ("refused", s[s.refused]), ("nothing yet", s[~s.applied & ~s.refused])):
            if len(part):
                rows.append([name, label, f"{len(part)} of {len(s)}", pct(part.old_fpr.mean()), pct(part.fpr.mean()),
                    pct(part.old_fnr.mean()), pct(part.fnr.mean()), pct(part.best_fnr.mean()), f"{part.checks.median():.0f}"])
    return table(["Data", "Decision", "Runs", "False alarms before", "after", "Misses before", "after", "Misses with the ideal threshold", "Checks"], rows, 2)


def notice_table(t):
    rows = []
    for data, name in ROWS.items():
        for p in (OURS, "drift test", "martingale (nonconform)"):
            d = t[(t.data == data) & (t.policy == p)]
            s, none = broken(d), d[d.condition == "none"]
            wrong = none.warned.notna() & ~none.low
            rows.append([name, p, pct(s.noticed.mean()), f"{s[s.noticed].warned.median():.0f}", f"{wrong.sum()} of {(~none.low).sum()}",
                f"{(none.warned.notna() & none.low).sum()} of {none.low.sum()}"])
    return table(["Data", "Method", "Broken thresholds noticed", "Median delay, items", "False warnings, nothing changed", "Warnings where the threshold was wrong from the start"], rows, 2)


def change_table(t):
    d = t[(t.policy == OURS) & (t.condition == "shift") & (t.data != "network")]
    rows = []
    names = {("MetalParts", "test1"): "ambient light", ("MetalParts", "test2"): "position", ("MetalParts", "test3"): "rotation",
        ("MetalParts", "test4"): "scale", ("MetalParts", "test5"): "background 1", ("MetalParts", "test6"): "background 2",
        ("PCB", "test1"): "time of day", ("PCB", "test2"): "time of day, auto white balance", ("PCB", "test3"): "rotation",
        ("PCB", "test4"): "position", ("PCB", "test5"): "shadow"}
    for (data, obj, change, detector), g in d.groupby(["data", "object", "change", "detector"], sort=False):
        rows.append([data, obj, names.get((obj, change), change), detector, pct(g.old_fpr.mean(), 0), pct(g.fpr.mean(), 0), pct(g.old_fnr.mean(), 0), pct(g.fnr.mean(), 0),
            pct(g.best_fnr.mean(), 0), pct(g.applied.mean(), 0), pct(g.refused.mean(), 0)])
    return table(["Data", "Object", "Change", "Detector", "False alarms before", "after", "Misses before", "after", "ideal", "New threshold", "Refused"], rows, 4)


def sample_table(t):
    rows = []
    for data, name in ROWS.items():
        for p in (OURS, "staleline, random sample"):
            s = broken(t[(t.data == data) & (t.policy == p)])
            both = s[s.applied]
            rows.append([name, "highest scores first" if p == OURS else "random sample", f"{len(both)} of {len(s)}", f"{both.checks.median():.0f}" if len(both) else "-",
                pct(both.fpr.mean()) if len(both) else "-", pct(both.fnr.mean()) if len(both) else "-"])
    return table(["Data", "What the person looks at", "New thresholds", "Median checks", "False alarms", "Misses"], rows, 2)


def matched(t, data):
    """Runs in which both ways of sampling gave a new threshold."""
    key = ["object", "detector", "change", "seed"]
    a, b = (broken(t[(t.data == data) & (t.policy == p)]).set_index(key) for p in (OURS, "staleline, random sample"))
    keep = a.index[a.applied].intersection(b.index[b.applied])
    return a.loc[keep], b.loc[keep]


def size_table(t):
    s = broken(t[t.policy == OURS])
    s = s.assign(size=pd.cut(s.old_fpr, [0.1, 0.2, 0.4, 0.7, 1.0], labels=["10 to 20%", "20 to 40%", "40 to 70%", "above 70%"]))
    rows = []
    for data, name in ROWS.items():
        for size, g in s[s.data == data].groupby("size", observed=True):
            seen = g[g.noticed]
            rows.append([name, size, len(g), pct(g.noticed.mean(), 0), f"{seen.warned.median():.0f}" if len(seen) else "-", f"{g.items_after.median():.0f}"])
    return table(["Data", "False alarms of the old threshold", "Runs", "Noticed", "Median delay, items", "Items in the stream after the change"], rows, 2)


def both_table(t):
    rows = []
    for data, name in ROWS.items():
        for p in ("never", "schedule", "CTA, window 128", OURS):
            g = t[(t.data == data) & (t.policy == p) & (t.condition == "both")]
            rows.append([name, p, pct(g.fpr.mean()), pct(g.fnr.mean()), pct(g.best_fnr.mean())])
    return table(["Data", "Policy", "False alarms", "Misses", "Misses with the ideal threshold"], rows, 2)


def wrong_table(t):
    rows = []
    for data, name in ROWS.items():
        for p, label in ((OURS, "0%"), (f"{OURS}, 5% wrong answers", "5%"), (f"{OURS}, 10% wrong answers", "10%")):
            d = t[(t.data == data) & (t.policy == p)]
            s, b = broken(d), d[d.condition == "burst"]
            a = s[s.applied]
            rows.append([name, label, pct(a.fpr.mean()) if len(a) else "-", pct(a.fnr.mean()) if len(a) else "-", pct(b.applied.mean()), pct(b.fnr.mean() - b.old_fnr.mean())])
    return table(["Data", "Wrong answers", "False alarms, new threshold", "Misses, new threshold", "Threshold moved although only defects increased", "Added misses there"], rows, 2)


def facts(t):
    f = {}
    ours = t[t.policy == OURS]
    for data in ROWS:
        d = ours[ours.data == data]
        s, burst, none = broken(d), d[d.condition == "burst"], d[d.condition == "none"]
        a = s[s.applied]
        lost = d[d.outcome == "refused: detector lost"]
        k = f"{data}_"
        f |= {k + "broken": len(s), k + "shift_runs": int((d.condition == "shift").sum()), k + "old_fpr": pct(s.old_fpr.mean()), k + "fpr": pct(s.fpr.mean()),
            k + "old_fnr": pct(s.old_fnr.mean()), k + "fnr": pct(s.fnr.mean()), k + "applied": len(a), k + "refused": int(s.refused.sum()),
            k + "applied_old_fpr": pct(a.old_fpr.mean()), k + "applied_fpr": pct(a.fpr.mean()), k + "applied_old_fnr": pct(a.old_fnr.mean()),
            k + "applied_fnr": pct(a.fnr.mean()), k + "applied_over": pct((a.fpr > 0.10).mean()), k + "checks": f"{a.checks.median():.0f}" if len(a) else "none",
            k + "checks90": f"{a.checks.quantile(0.9):.0f}" if len(a) else "none", k + "noticed": pct(s.noticed.mean(), 0), k + "delay": f"{s[s.noticed].warned.median():.0f}",
            k + "burst_added": pct((burst.fnr - burst.old_fnr).mean()), k + "lost": len(lost), k + "lost_right": pct((lost.best_fnr > 0.5).mean(), 0),
            k + "false_warnings": int((none.warned.notna() & ~none.low).sum()), k + "quiet_runs": int((~none.low).sum()), k + "raw_warnings": int(none.warned.notna().sum()), k + "none_runs": len(none)}
        for p, n in (("schedule", "schedule"), ("most recent", "recent"), ("drift test", "drift"), ("CTA, window 128", "cta")):
            q = t[(t.data == data) & (t.policy == p)]
            qb, qs = q[q.condition == "burst"], broken(q)
            f |= {f"{k}{n}_burst_added": pct((qb.fnr - qb.old_fnr).mean()), f"{k}{n}_fpr": pct(qs.fpr.mean()), f"{k}{n}_fnr": pct(qs.fnr.mean())}
        x, y = matched(t, data)
        f |= {k + "matched": len(x), k + "matched_checks": f"{x.checks.median():.0f}", k + "random_checks": f"{y.checks.median():.0f}",
            k + "matched_fpr": pct(x.fpr.mean()), k + "random_fpr": pct(y.fpr.mean()), k + "matched_fnr": pct(x.fnr.mean()), k + "random_fnr": pct(y.fnr.mean()),
            k + "applied_lost": int((a.best_fnr > 0.5).sum()), k + "lost_share": pct((s.best_fnr > 0.5).mean(), 0), k + "applied_best": pct(a.best_fnr.mean()),
            k + "refused_best": pct(s[s.refused].best_fnr.mean()), k + "late": int((~s.applied & ~s.refused).sum())}
        if len(a):
            lo, hi = interval(a, "fpr")
            f[k + "applied_fpr_interval"] = f"{100 * lo:.1f} to {100 * hi:.1f}%"
            lo, hi = interval(a, "fnr")
            f[k + "applied_fnr_interval"] = f"{100 * lo:.1f} to {100 * hi:.1f}%"
    return f


def predictions(t):
    """The five predictions of docs/protocol.md, checked by code."""
    rows = []
    for data, name in ROWS.items():
        d = t[t.data == data]
        o = d[d.policy == OURS]
        s, none = broken(o), o[o.condition == "none"]
        add = lambda p: (lambda b: (b.fnr - b.old_fnr).mean())(d[(d.policy == p) & (d.condition == "burst")])
        a, lost = s[s.applied], o[o.outcome == "refused: detector lost"]
        mark = lambda ok, text: f"{'yes' if ok else 'NO'} ({text})"
        right = (lost.best_fnr > 0.5).mean()
        quiet = none[~none.low]
        rows.append([name, mark(s.fpr.mean() <= 0.10, pct(s.fpr.mean())),
            mark(add(OURS) <= 0.02 and min(add("schedule"), add("most recent")) >= 0.10, f"{pct(add(OURS))}; {pct(add('schedule'))}; {pct(add('most recent'))}"),
            mark(a.checks.median() <= 20, f"{a.checks.median():.0f}") if len(a) else "no new threshold",
            mark(quiet.warned.notna().mean() <= 0.02, f"{quiet.warned.notna().sum()} of {len(quiet)}") if len(quiet) else "no quiet run",
            mark(right >= 0.8, f"{pct(right, 0)} of {len(lost)}") if len(lost) else "no refusal"])
    return table(["Held-out data", "P1: false alarms at most 10%", "P2: burst, added misses (ours; schedule; most recent)", "P3: at most 20 checks", "P4: false warnings at most 2%", "P5: refusals right in 80%"], rows)


def figure(t, path):
    plt.rcParams.update({"font.family": ["Manrope", "DejaVu Sans"], "text.color": "#152344", "axes.labelcolor": "#152344", "axes.edgecolor": "#152344", "xtick.color": "#152344", "ytick.color": "#152344", "figure.facecolor": "#EDF1F5", "axes.facecolor": "#EDF1F5",
        "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), sharex=True, sharey=True)
    look = {"never": ("#7E93BC", "o", "never"), "schedule": ("#FF6B5B", "s", "schedule"), "most recent": ("#FF6B5B", "^", "most recent"),
        "drift test": ("#FF6B5B", "D", "drift test"), "CTA, window 128": ("#152344", "P", "CTA"), OURS: ("#214CE8", "*", "staleline")}
    for ax, (data, name) in zip(axes, ROWS.items(), strict=True):
        for p, (color, marker, label) in look.items():
            d = t[(t.data == data) & (t.policy == p)]
            shift, burst = broken(d), d[d.condition == "burst"]
            ax.scatter(100 * shift.fpr.mean(), 100 * (burst.fnr - burst.old_fnr).mean(), c=color, marker=marker,
                s=260 if p == OURS else 80, label=label, zorder=3)
        ax.axvline(10, color="#A8C2EB", lw=1, zorder=0)
        ax.set_title(name, fontsize=12, weight="bold")
        ax.set_xlabel("False alarms after conditions changed (%)")
    axes[0].set_ylabel("Added misses when real defects rise (points)")
    axes[0].set_xlim(-3, 100)
    axes[0].set_ylim(-5, 100)
    axes[-1].legend(loc="upper right", fontsize=9.5, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    t = load("test")
    dev = load("dev")
    times = json.loads((RESULTS / "time_test.json").read_text())
    order = pd.read_csv(RESULTS / "time_order.csv")
    timed = order[order.order == "time"]
    promise = json.loads((RESULTS / "simulation.json").read_text())
    cases = {k: v for k, v in promise.items() if isinstance(v, dict)}
    values = facts(t) | {
        "sizes": size_table(t), "both": both_table(t),
        "quiet_items": f"{promise['quiet_items']:,}", "quiet_warnings": promise["false_warnings"], "worst_promise": pct(max(v["above_limit"] for v in cases.values())),
        "promise_table": table(["Simulated change", "New thresholds", "Mean false alarms", "Above the 10% limit", "Median checks"],
            [[k, f"{v['new_thresholds']} of {v['runs']}", pct(v["mean_false_alarms"]), pct(v["above_limit"]), f"{v['median_checks']:.0f}"] for k, v in cases.items()]),
        "runs": f"{len(t[t.policy == OURS]):,}",
        "ms": f"{times[OURS]:.2f}", "limit": pct(Settings.limit, 0), "max_defects": pct(Settings.max_defects, 0), "window": Settings.window,
        "visa_drift_noticed": pct(broken(t[(t.data == "visa") & (t.policy == "drift test")]).noticed.mean(), 0),
        "network_cta_never": pct(broken(t[(t.data == "network") & (t.policy == "never")]).fnr.mean()),
        "visa_small_noticed": pct((lambda s: s[s.old_fpr <= 0.2].noticed.mean())(broken(t[(t.data == "visa") & (t.policy == OURS)])), 0),
        "policy_visa": policy_table(t, "visa"), "policy_robustad": policy_table(t, "robustad"), "policy_network": policy_table(t, "network"),
        "decisions": decision_table(t), "notice": notice_table(t), "changes": change_table(t), "samples": sample_table(t), "wrong": wrong_table(t),
        "predictions": predictions(t), "dev_predictions": predictions(dev),
        "time_warned": int(timed.warned_at.notna().sum()), "time_devices": len(timed), "time_right": int((timed.alarm_rate_after_warning > 0.10).sum()),
        "shuffled_warned": int(order[order.order == "shuffled"].warned_at.notna().sum()),
        "time_table": table(["Device", "Items", "Alarms", "Warning at item", "Alarms in the next 200", "Martingale at item"], [[r.device, r["items"], pct(r.alarm_rate),
            "-" if np.isnan(r.warned_at) else f"{r.warned_at:.0f}", "-" if np.isnan(r.alarm_rate_after_warning) else pct(r.alarm_rate_after_warning),
            "-" if np.isnan(r.martingale_at) else f"{r.martingale_at:.0f}"] for _, r in timed.iterrows()]),
    }
    (RESULTS / "summary.json").write_text(json.dumps({k: v for k, v in values.items() if "\n" not in str(v)}, indent=1) + "\n")
    figure(t, ROOT / "docs/results.png")
    for source, target in (("docs/readme_text.md", "README.md"), ("docs/report_text.md", "docs/REPORT.md")):
        text = (ROOT / source).read_text()
        text = re.sub(r"\{\{(\w+)\}\}", lambda m: str(values[m[1]]), text)
        (ROOT / target).write_text(text)


if __name__ == "__main__":
    main()
