![staleline: scores move up, so the old threshold now raises false alarms](docs/cover.png)

# staleline

[![Tests](https://github.com/hei1sme/staleline/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/hei1sme/staleline/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-214CE8)
[![Code license: MIT](https://img.shields.io/badge/code-MIT-214CE8)](LICENSE)

**Your model raises an alarm above a threshold. Is that threshold still right?**

New light on a production line or a new device in a network changes the scores of normal items. The old threshold then
floods you with false alarms. The usual cure is to recalibrate on recent scores. But if the scores rose because there
are *more real defects*, that cure hides them.

staleline watches the scores of any model and gives one of three answers: **threshold still fine**, **threshold not
trustworthy**, or **not enough evidence, please look at these items**. It never moves a threshold by itself. When a
new one is needed, it tells you which few items to check, and it refuses if no threshold can help.

![The page asks a person to look at a few items](docs/page.png)

## The main number

**{{visa_matched_checks}} human checks instead of {{visa_random_checks}}.** On product images with kinds of change that we had kept aside, a new threshold needed a
median of {{visa_matched_checks}} checks, because staleline asks for the highest scores first. Checking a random sample needed {{visa_random_checks}} for the same
promise. False alarms fell from {{visa_applied_old_fpr}} to {{visa_applied_fpr}}. **Missed defects rose from {{visa_applied_old_fnr}} to {{visa_applied_fnr}}**; with the best possible threshold for
the new images they would be {{visa_applied_best}}. A threshold trades one error for the other, so we always show both.

![False alarms after a change against misses hidden when defects rise](docs/results.png)

Bottom left is best. The orange methods recalibrate on recent scores. They get few false alarms, but hide real defects when
defects become more frequent. staleline added no misses there. It stays to the right when it refuses a new threshold or has not
noticed a small change. **CTA, a published method that needs no labels, does better than staleline in this picture** on two of
the three sets. The picture leaves out what its new thresholds miss: {{network_cta_fnr}} of the attacks on the new devices ({{network_cta_never}} before), without a warning.

All tables: **[technical report](docs/REPORT.md)**. The design was [written down first](docs/protocol.md).

## Try it

Python 3.11 or later. No GPU, no key, no other download.

```bash
git clone https://github.com/hei1sme/staleline.git && cd staleline
python -m venv .venv && source .venv/bin/activate
pip install -e .
staleline demo            # three real score streams, a few seconds
staleline serve --demo    # be the inspector: http://localhost:8765
```

In the page, start the line, then dim the light or add defects. The page stops and asks you to look at circuit boards.

## Use it with your model

```python
from staleline import Monitor

monitor = Monitor(normal_scores, threshold=0.8)       # scores of normal items; higher = more abnormal

status = monitor.update(score, id="item-1042")        # for every new item
status.verdict                                        # "ok", "not_trustworthy" or "not_enough_evidence"
status.check                                          # items a person should look at now
status.wait                                           # items that must still arrive first

monitor.check("item-1042", defect=False)              # what the person saw
monitor.challenge(scores_of_known_defects)            # optional: score known bad items again
proposal = monitor.recalibrate()                      # "apply", "refuse" or "wait", with a reason
if proposal.action == "apply":
    monitor.apply()
```

The same steps work from any language with the command line. Its log is also the saved state, and it notices edited lines:

```bash
staleline start normal.csv --threshold 0.8
staleline score new.csv
staleline check item-1042 normal
staleline recalibrate --apply
staleline log
```

`staleline status` ends with exit code 0 (fine), 1 (not trustworthy) or 2 (not enough evidence). `staleline serve` offers
the same as a web page and JSON service on your own computer.

## How it decides

1. **Watch the alarms.** If alarms come more often than the allowed {{limit}} false alarms plus the usual defects explain,
   ask. If they come more often than even {{max_defects}} defects could explain, or if the scores drop, normal items must have changed.
2. **Ask about a few alarms.** Mostly false alarms: the threshold is broken. Mostly real defects: keep it.
3. **Check from the top.** Take the last {{window}} items and look at them from the highest score down, until enough normal
   items are found. The next threshold goes there. Real defects on the way are not counted, so they cannot push it up.
4. **Refuse if it cannot help.** If known defects are missed even with the new threshold, say so and change nothing.

## What did not work

- **Our first prediction failed.** We expected at most 10% false alarms after every kind of change. It was {{visa_fpr}},
  {{robustad_fpr}} and {{network_fpr}} on the three held-out sets, because staleline often refuses or does not notice in time.
- **A method without labels had fewer false alarms.** On VisA, CTA reached {{visa_cta_fpr}} false alarms and staleline {{visa_fpr}}, with {{visa_cta_burst_added}} added misses when
  defects rose. If you only want few false alarms, use CTA. staleline adds the refusal and a check by a person.
- **Small damage goes unseen.** When 10 to 20% of normal items raised an alarm, staleline noticed it in only {{visa_small_noticed}} of the runs on
  VisA. The simple drift test noticed broken thresholds more often ({{visa_drift_noticed}} against {{visa_noticed}}), but then it moves the threshold blindly.
- **Refusing is not repairing.** On photos with recorded changes staleline refused in {{robustad_refused}} of {{robustad_broken}} runs. That was right, because the
  best possible threshold would have missed {{robustad_refused_best}} of the defects. But the false alarms stay until somebody fixes the cause.
- **It should have refused more.** On the same photos it allowed {{robustad_applied}} new thresholds that miss {{robustad_applied_fnr}} of the defects. Ten known defects were too few to be sure.
- **Real time order breaks a promise.** In network traffic in its true order, staleline asked for checks on {{time_warned}} of {{time_devices}} devices without any
  attack, and only {{time_right}} of those warnings were right by our rule.

## Limits

- Scores alone cannot separate changed conditions from more defects. If nobody can look at items, staleline can only warn.
- The promise about rare false warnings needs items that do not depend on each other. Video frames and network flows do.
- A drop in scores is noticed, but a detector that silently misses more defects at unchanged scores is not.
- The person must be right. We tested 5% and 10% wrong answers, not real people.
- Defect rates, sudden changes and random item order in our tests are choices, not measurements of a real line. Nobody has used this in production.

## Related work

- [CTA](https://arxiv.org/abs/2612.09701) recalibrates without labels, proves what scores cannot tell, and says that a few labelled normal images would be
  needed to close the gap. That sentence started this project.
- [nonconform](https://github.com/OliverHennhoefer/nonconform) certifies thresholds and monitors streams with conformal martingales. Use it if you want a
  calibrated detector rather than a decision about an old threshold. We compare with its monitor.
- [online-cp](https://github.com/egonmedhatten/online-cp), [frouros](https://github.com/IFCA-Advanced-Computing/frouros) and [evidently](https://github.com/evidentlyai/evidently) detect
  drift in general. [MLDemon](https://arxiv.org/abs/2104.13621) decides when to buy labels to track accuracy.
- [ShiftBench](https://arxiv.org/abs/2612.00491) and [anomalib](https://github.com/open-edge-platform/anomalib) cover benchmarks and detectors for product images.

We did not find a tool that joins the question to a person, the check from the top and the refusal. If you know one, please open an issue.

## Development

```bash
pip install -e ".[bench,test]"
pytest
python bench/evaluate.py test    # replays the saved scores, one or two minutes
python bench/report.py           # rebuilds this README, the report and the figure
```

This README is generated from `docs/readme_text.md`.

## Licence and credits

Code: MIT. The scores and the small images come from data under CC BY 4.0, changed by us (resized, dimmed, scored):
[VisA](https://github.com/amazon-science/spot-diff) (Zou et al., 2022), [RobustAD](https://huggingface.co/datasets/AmazonScience/RobustAD) (Pemula et al., 2025) and
[N-BaIoT](https://archive.ics.uci.edu/dataset/442/detection+of+iot+botnet+attacks+n+baiot) (Meidan et al., 2018). Details: [data and licences](docs/data.md). Built by [Le Nguyen Gia Hung](https://heiisme.me) with the help of Claude Code.
