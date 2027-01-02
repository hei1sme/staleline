# Protocol

Written on 30 December 2026, before any score of the image or network data was computed. Until then only simulated
normal scores had been used, to check that the code does what it should. Later changes are listed at the end.

## Question

When conditions change, can a system tell from its scores that its alarm threshold can no longer be trusted, decide
when it should *not* recalibrate by itself, and say how many human-checked items it needs to recalibrate safely?

## What is known

- [CTA](https://arxiv.org/abs/2612.09701) moves the threshold without labels. Its authors prove that scores alone
  cannot always tell changed normal items from more defects (their Proposition 4), and write that closing the gap
  "needs more than scores, such as a few labelled normal images". staleline studies that part: when to ask a person,
  what to show them, and when to refuse.
- [nonconform](https://github.com/OliverHennhoefer/nonconform) certifies a threshold from normal scores and
  watches a stream with conformal martingales. We compare with its monitor.
- Sequential detection (Page, 1954; Shin, Ramdas and Rinaldo, 2024) and distribution-free tolerance limits
  (Wilks, 1941) are standard. We use them, we did not invent them.

We did not find a tool that joins the three steps. That is not a claim that none exists.

## Settings, fixed for all data

The defaults of `Settings`: target 5%, limit 10%, confidence 95%, window 60, usual defects 2%, at most 50% defects,
10,000 items between false warnings, 40 checks at most, 50% misses at most. One exception: window 40 for RobustAD, whose
sets hold only 60 to 120 normal images. Nothing is tuned per dataset.

## Data

| Part | Data | Changes | Use |
|---|---|---|---|
| Images, development | VisA: candle, pcb1 | darker, brighter (synthetic) | may guide fixes |
| Images, held out | VisA: cashew, macaroni1, pcb3, pipe_fryum | warm light, side light, defocus, sensor noise (synthetic) | looked at once |
| Images, held out | RobustAD: metal parts, circuit boards | all 11 recorded changes, 4 of them of the light | looked at once |
| Network, development | N-BaIoT devices 1 to 4 | 4 changes of device | may guide fixes |
| Network, held out | N-BaIoT devices 5 to 9 | all 20 ordered changes of device | looked at once |

So the held-out part has other objects, other kinds of change, other devices and one whole dataset.
All three sources are CC BY 4.0 (VisA, RobustAD: their own pages; N-BaIoT: UCI).

Detectors are frozen. Images: distance of the most unusual patch to a memory of normal patches, with DINOv2-S/14
and with WideResNet-50 features. Network: an isolation forest on the 115 traffic statistics of the first device.
Attack: BASHLITE scan.

## Streams

For every seed the items are split into parts that do not overlap: memory of the detector (fixed), reference,
stream before the change, stream after it, known defects (10), and audit. The audit part is never streamed. Rates are
measured on it with the threshold in force at the end. 40 seeds for each unit (object or pair, change, detector).

| Condition | After the change point |
|---|---|
| none | nothing changes, 2% defects |
| shift | normal and defective items both come from the new condition, 2% defects |
| burst | no new condition, 40% defects |
| both | new condition and 30% defects |

Items are drawn in random order. A separate test feeds network traffic in its real time order.

## Measures

Truth: the old threshold is *too low* if its audit false-alarm rate is above 10%. It is *too high* if it
misses at least 5 points more defects than the threshold at the 95% quantile of the audit normals.

1. Delay: items from the change to the first warning, for runs whose threshold is really broken; and the share noticed.
2. False warnings: share of runs with a warning when nothing changed.
3. False-alarm rate **and** miss rate, always together, before and after.
4. Human checks, with known defects counted separately.
5. Refusals, and whether they were right: a refusal because the detector is lost is right if the threshold at the
   95% quantile of the audit normals misses more than half of the defects.
6. Time for one item.

People are simulated with the true labels. We repeat the test with 5% and 10% wrong answers.

## Compared with

- never recalibrate;
- recalibrate on a schedule: every 100 items, 95% quantile of the last 60 scores;
- recalibrate on the most recent scores: the same after every item;
- drift test: Kolmogorov-Smirnov on the last 60 scores against the reference, every 10 items at p < 0.001, then the same
  quantile;
- CTA, written again from the equations of the paper (tail level 0.05, update every 16 items), with the paper's window of 128
  and, because our streams are short, also with 32;
- checking a random sample instead of the highest items, with the same window (for the number of checks);
- nonconform's simple jumper martingale (for delay and false warnings only).

## Predictions

On held-out data, for each of the three held-out rows:

- P1. After `shift`, when the threshold was too low, staleline ends with a mean false-alarm rate of at most 10%.
- P2. In `burst`, staleline raises the miss rate by at most 2 points; schedule and most-recent raise it by at least 10.
- P3. The median number of checks for a new threshold is at most 20. A random sample needs at least 29 normal items before it
  can back any threshold at this limit and confidence.
- P4. With `none`, at most 2% of runs give a warning.
- P5. At least 80% of the refusals because the detector is lost are right.

We make no prediction for the miss rate after recalibration. We expect it to rise where the change hurts the detector.

## Budget

At most 3 Colab units, one hour of CPU time per evaluation, 500 MB of local downloads.

## Known limits, before we start

- Without labels a change of the defect rate can look like a change of conditions. That is why a person is asked.
- The promise about false warnings needs items that do not depend on each other. Network traffic and video frames do.
- Checks are assumed to be right, and a person must still be able to look at the item.
- 2% to 40% defects and sudden changes are our choice, not a measurement of real production lines.

## Changes after this version

1. Before any evaluation was run or any score was looked at: CTA updates every 16 items as in the paper (we had written 8)
   and is also run with a window of 32. Sizes of the parts, as normal items: VisA 100 reference, 60 before, 140 after,
   100 audit; network 300, 150, 400, 500; RobustAD 90 from its training set, 60 (30 without a change), 70% of the new set
   (60 without a change), and the rest for audit. In `burst` and `both` the stream after the change is as long as the
   defects allow.
2. At the same time: with `none`, a warning counts as false only if the old threshold is not too low by the definition
   above. RobustAD's test images differ from its training images, so its threshold can be wrong from the start. The
   raw share of warnings is reported too.
3. **2 January 2027, correction after publication.** The up to five defects of the stream before the change were drawn from
   all defects, so some were also known or audit items. They now come from defects that are in neither part. The saved
   scores are the same; the runs were replayed. On VisA: median checks 8 -> 9, and 34 -> 35 for a random sample; runs with
   a new threshold 263 -> 259 of 620; in these, false alarms 3.4% -> 3.1%, misses 46.2% -> 47.6%. Broken thresholds left
   after all changes: 17.1% -> 17.3% false alarms. The published code still
   gives the published runs exactly. The corrected replay also draws other random streams, so these differences are not
   the effect of the overlap alone. No prediction changed between yes and no. Times per item were not measured again.
