"""The ways to handle a threshold that we compare. Every policy sees one score at a time."""

from __future__ import annotations

from collections import deque

import numpy as np
from scipy.stats import ks_2samp

from staleline import Monitor

ALPHA = 0.05


def quantile(scores, level=1 - ALPHA):
    return float(np.quantile(scores, level, method="higher"))


class Never:
    """Keep the first threshold."""

    def __init__(self, reference, window, seed):
        self.reference, self.window = np.asarray(reference), window
        self.threshold = quantile(reference)
        self.recent, self.n = deque(maxlen=self.keep()), 0
        self.checks = 0
        self.warned_at = None
        self.outcome = "kept"

    def keep(self):
        return self.window

    def update(self, score, key):
        self.recent.append(score)
        self.n += 1
        self.step()

    def step(self):
        pass

    def answer(self, truth, known_defects):
        pass


class Schedule(Never):
    """Every 100 items: the 95% quantile of the last scores."""

    every = 100

    def step(self):
        if self.n % self.every == 0 and len(self.recent) == self.window:
            self.threshold = quantile(self.recent)


class Recent(Schedule):
    """The same after every item."""

    every = 1


class DriftTest(Never):
    """Kolmogorov-Smirnov test every 10 items; if it fires, the 95% quantile of the last scores."""

    def step(self):
        if self.n % 10 == 0 and len(self.recent) == self.window:
            if ks_2samp(self.recent, self.reference, method="asymp").pvalue < 0.001:
                self.warned_at = self.n if self.warned_at is None else self.warned_at
                self.threshold = quantile(self.recent)
                self.reference = np.array(self.recent)


class CTA(Never):
    """Compensated tail anchor, written from equations 1 and 2 of arXiv 2612.09701 (Section 3, Appendix A)."""

    level, most, warmup = 0.05, 0.9, 64

    def __init__(self, reference, window, seed):
        super().__init__(reference, window, seed)
        self.first = self.threshold
        self.anchor = np.quantile(self.reference, self.level)

    def keep(self):
        return 128

    def step(self):
        if self.n % 16 or len(self.recent) < self.warmup:
            return
        scores = np.array(self.recent)
        for _ in range(3):
            share = np.clip((np.mean(scores > self.threshold) - ALPHA) / (1 - ALPHA), 0, self.most)
            self.threshold = float(self.first + np.quantile(scores, self.level * (1 - share)) - self.anchor)


class CTAShort(CTA):
    """The same with a window of 32, which the paper reports as faster."""

    warmup = 32

    def keep(self):
        return 32


class Staleline(Never):
    """This project. `answer` plays the person: it checks what is asked and applies what is proposed."""

    sample = "top"

    def __init__(self, reference, window, seed, wrong=0.0, **settings):
        super().__init__(reference, window, seed)
        self.monitor = Monitor(reference, self.threshold, window=window, seed=seed, **settings)
        self.wrong, self.rng = wrong, np.random.default_rng(seed + 1)
        self.phases = []
        self.done = False

    def update(self, score, key):
        self.n += 1
        if self.done:
            return
        self.monitor.update(score, key)
        if self.monitor.episode and self.warned_at is None:
            self.warned_at = self.n
            self.first_phase = self.monitor.episode.phase

    def answer(self, truth, known_defects):
        m = self.monitor
        if self.done or m.episode is None:
            return
        status = m.status()
        while status.check:
            for key in status.check:
                seen = truth(key) ^ (self.rng.random() < self.wrong)
                status = m.check(key, bool(seen))
                self.checks += 1
        if m.episode is None:
            self.outcome = "kept after checks"
            return
        if m.episode.phase == "setting" and m.episode.window is not None:
            if not m.episode.challenge:
                m.challenge(known_defects)
            p = m.recalibrate()
            if p.action == "apply":
                m.apply()
                self.threshold, self.outcome = m.threshold, "new threshold"
            elif p.action == "refuse":
                self.outcome = "refused: detector lost" if p.miss_range and p.miss_range[0] > m.settings.max_miss else "refused: too many defects"
                self.done = True


POLICIES = {
    "never": Never,
    "schedule": Schedule,
    "most recent": Recent,
    "drift test": DriftTest,
    "CTA, window 128": CTA,
    "CTA, window 32": CTAShort,
    "staleline": Staleline,
}
