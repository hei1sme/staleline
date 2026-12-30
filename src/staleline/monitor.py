"""Watch a stream of scores and say whether its alarm threshold can still be trusted."""

from __future__ import annotations

import math
import random
from collections import deque
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field

import numpy as np

from .stats import RateAlarm, allowed_above, normals_needed, rate_high, rate_low

OK = "ok"
BROKEN = "not_trustworthy"
UNSURE = "not_enough_evidence"

LOOKS = (5, 10, 20)  # numbers of checked alarms at which the first question is answered


@dataclass(frozen=True)
class Settings:
    target: float = 0.05  # false-alarm rate a new threshold aims for
    limit: float = 0.10  # above this false-alarm rate the threshold counts as broken
    confidence: float = 0.95
    window: int = 60  # items used to set a new threshold
    expected_defects: float = 0.02  # usual share of real defects
    max_defects: float = 0.5  # the share of real defects is never above this
    quiet: int = 10_000  # mean number of items between two false warnings, at least
    max_checks: int = 40  # human checks allowed for one warning
    max_miss: float = 0.5  # a detector that misses more than this is not worth a new threshold
    seed: int = 0

    def __post_init__(self):
        for name in ("target", "limit", "confidence", "max_defects", "max_miss"):
            if not 0 < getattr(self, name) < 1:
                raise ValueError(f"{name} must lie between 0 and 1")
        if not 0 <= self.expected_defects < self.max_defects:
            raise ValueError("expected_defects must be at least 0 and below max_defects")
        if self.target > self.limit:
            raise ValueError("target must not be above limit")
        need = normals_needed(self.limit, self.confidence)
        if self.window < need:
            raise ValueError(f"window must be at least {need} for this limit and confidence")


@dataclass(frozen=True)
class Status:
    verdict: str
    reason: str
    threshold: float
    alarm: bool | None = None  # did the last item raise an alarm?
    check: tuple[str, ...] = ()  # items a person should look at now
    wait: int = 0  # items that must still arrive before the next step
    checks_done: int = 0  # human checks since the warning

    def as_dict(self) -> dict:
        return {**asdict(self), "check": list(self.check)}


@dataclass(frozen=True)
class Proposal:
    action: str  # "apply", "refuse" or "wait"
    reason: str
    threshold: float | None = None
    checks: int = 0
    normals_above: int = 0
    defects_found: int = 0
    false_alarm_bound: float | None = None
    miss_range: tuple[float, float] | None = None  # None: nobody measured it
    as_dict = asdict


@dataclass
class _Episode:
    """Everything between a warning and its answer."""

    onset: int
    phase: str  # "asking", "setting" or "refused"
    why: str
    checks: int = 0
    sample: list[str] = field(default_factory=list)  # random alarms, for the first question
    window: list[str] | None = None  # items for the new threshold, highest score first
    challenge: list[float] = field(default_factory=list)


class Monitor:
    """Scores must be higher for items that look more abnormal.

    reference: scores of normal items from the time the threshold was set.
    threshold: an item raises an alarm when its score is above it. Default: the (1 - target) quantile.
    """

    def __init__(self, reference: Iterable[float], threshold: float | None = None, **settings):
        self.settings = Settings(**settings)
        reference = self._clean(reference)
        if len(reference) < 20:
            raise ValueError("at least 20 reference scores are needed")
        if threshold is None:
            threshold = float(np.quantile(reference, 1 - self.settings.target, method="higher"))
        self._rng = random.Random(self.settings.seed)
        self._items: deque[tuple[str, float]] = deque(maxlen=5000)
        self._scores: dict[str, float] = {}
        self._labels: dict[str, bool] = {}
        self._asked: set[str] = set()
        self._seen = 0
        self._start(reference, float(threshold))

    @staticmethod
    def _clean(scores: Iterable[float]) -> np.ndarray:
        values = np.asarray(list(scores), dtype=float)
        if values.ndim != 1 or not np.all(np.isfinite(values)):
            raise ValueError("scores must be finite numbers")
        return values

    def _start(self, reference: np.ndarray, threshold: float) -> None:
        s = self.settings
        self.threshold = threshold
        self._middle = float(np.median(reference))
        bar = 3 * s.quiet  # three alarms share the promise about false warnings
        usual = s.expected_defects + (1 - s.expected_defects) * s.limit
        flood = s.max_defects + (1 - s.max_defects) * s.limit
        # The middle of the reference is itself an estimate, so a small reference gets more slack.
        low = min(0.9, 0.65 + 1.64 * 0.5 / math.sqrt(len(reference)))
        self._usual = usual
        self._ask = RateAlarm(usual, (0.2, 0.35, 0.6, 0.9), bar, self._seen)
        self._flood = RateAlarm(flood, (0.75, 0.9, 0.99), bar, self._seen)
        self._sunk = RateAlarm(low, (0.85, 0.95, 0.99), bar, self._seen)
        self._alarms: deque[bool] = deque(maxlen=1000)
        self._held = False
        self.episode: _Episode | None = None
        self.proposal: Proposal | None = None

    @property
    def seen(self) -> int:
        return self._seen

    @property
    def holding(self) -> bool:
        """Is the threshold being kept because checks showed real defects?"""
        return self._held

    # ---- the stream

    def update(self, score: float, id: str | None = None) -> Status:
        """Take the next score."""
        score = float(score)
        if not math.isfinite(score):
            raise ValueError("score must be a finite number")
        id = str(self._seen) if id is None else str(id)
        if id in self._scores:
            raise ValueError(f"item {id!r} was already seen")
        if len(self._items) == self._items.maxlen:
            old, _ = self._items[0]
            self._scores.pop(old, None)
            self._labels.pop(old, None)
            self._asked.discard(old)
        self._items.append((id, score))
        self._scores[id] = score
        self._seen += 1
        alarm = score > self.threshold
        self._alarms.append(alarm)
        self._ask.update(alarm)
        self._flood.update(alarm)
        self._sunk.update(score < self._middle)  # strictly: equal scores are not a drop
        self._judge()
        return self.status(alarm)

    def _judge(self) -> None:
        e = self.episode
        if e is None or e.phase == "asking":
            found = None
            if self._sunk.fired:
                found = self._sunk, (
                    "Scores have dropped. Real defects cannot cause that, so normal items look different now "
                    "and the threshold may let defects pass."
                )
            elif self._flood.fired:
                found = self._flood, (
                    f"More items raise an alarm than {self.settings.max_defects:.0%} real defects could explain, "
                    "so normal items raise false alarms."
                )
            if found:
                channel, why = found
                if e is None:
                    self.episode = _Episode(channel.start, "setting", why)
                else:
                    e.phase, e.why = "setting", why
        if self.episode is None and self._ask.fired:
            why = (
                "Alarms have become more frequent. The scores cannot show whether normal items look different "
                "or real defects have increased. Do not recalibrate yet: look at a few alarms."
            )
            self.episode = _Episode(self._ask.start, "asking", why)
        e = self.episode
        if e and e.phase == "asking" and self._ask.value < 1 and not e.checks:
            self.episode = None  # the alarms went back to normal before anyone looked
        if self._held and sum(self._last_alarms()) <= self._usual * self.settings.window:
            self._hold(self._usual)
            self._held = False
        if e and e.phase == "setting" and e.window is None:
            recent = self._recent(e.onset)[-self.settings.window :]
            if len(recent) == self.settings.window:
                e.window = [i for i, _ in sorted(recent, key=lambda x: -x[1])]

    def _last_alarms(self) -> list[bool]:
        return list(self._alarms)[-self.settings.window :]

    def _hold(self, null: float) -> None:
        self._ask = RateAlarm(null, (0.2, 0.35, 0.6, 0.9, 0.97), 3 * self.settings.quiet, self._seen)

    def _recent(self, onset: int) -> list[tuple[str, float]]:
        n = min(len(self._items), self._seen - onset)
        return list(self._items)[len(self._items) - n :]

    # ---- the person

    def _wanted(self) -> tuple[list[str], int]:
        """Items to look at now, and how many items must still arrive first."""
        items, wait = self._next()
        self._asked.update(items)
        return items, wait

    def _next(self) -> tuple[list[str], int]:
        e = self.episode
        if e is None or e.phase == "refused":
            return [], 0
        left = self.settings.max_checks - e.checks
        if e.phase == "asking":
            open_ = [i for i in e.sample if i not in self._labels]
            if open_:
                return open_, 0
            goal = next((n for n in LOOKS if n > len(e.sample)), len(e.sample))
            pool = [i for i, s in self._recent(e.onset) if s > self.threshold and i not in e.sample]
            need = min(goal - len(e.sample), left)
            if len(pool) < need:
                return [], need - len(pool)
            e.sample += self._rng.sample(pool, need)
            return [i for i in e.sample if i not in self._labels], 0
        if e.window is None:
            return [], self.settings.window - min(self.settings.window, self._seen - e.onset)
        above, _, allowed = self._walk()
        if allowed is None or above > allowed:
            return [], 0
        todo = [i for i in e.window if i not in self._labels]
        return todo[: min(allowed + 1 - above, left)], 0

    def _walk(self) -> tuple[int, int, int | None]:
        """Go down the window from the highest score: normals and defects met, and normals allowed above."""
        normals = defects = seen = 0
        for i in self.episode.window:
            if i not in self._labels:
                break
            seen += 1
            defects += self._labels[i]
            normals += not self._labels[i]
            allowed = self._allowed(defects, seen)
            if allowed is None or normals > allowed:
                return normals, defects, allowed
        return normals, defects, self._allowed(defects, seen)

    def _allowed(self, defects: int, seen: int) -> int | None:
        s = self.settings
        hidden = math.ceil(s.expected_defects * (s.window - seen))
        return allowed_above(s.window - defects - hidden, s.limit, s.confidence, s.target)

    def check(self, id: str, defect: bool) -> Status:
        """Record what a person saw. Only items that were asked for are taken, so the sample stays fair."""
        id = str(id)
        e = self.episode
        self._wanted()
        if id not in self._asked:
            raise ValueError(f"item {id!r} was not asked for")
        if id in self._labels:
            raise ValueError(f"item {id!r} was already checked")
        self._labels[id] = bool(defect)
        if e is None:
            return self.status()  # asked for earlier, but the answer was found without it
        e.checks += 1
        if e.phase == "asking" and all(i in self._labels for i in e.sample):
            self._answer()
        if e.phase == "setting":
            self._judge()
        return self.status()

    def _answer(self) -> None:
        """Were the checked alarms mostly false?"""
        s, e = self.settings, self.episode
        n = len(e.sample)
        if n not in LOOKS and e.checks < s.max_checks:
            return
        false = sum(not self._labels[i] for i in e.sample)
        risk = (1 - s.confidence) / (2 * len(LOOKS))
        recent = self._recent(e.onset)
        alarms = sum(x > self.threshold for _, x in recent)
        rate = rate_low(alarms, len(recent), risk) * rate_low(false, n, risk)
        text = f"{false} of {n} checked alarms were false"
        if rate > s.limit:
            e.phase, e.why = "setting", f"{text}: at least {rate:.0%} of normal items raise an alarm."
        elif rate_high(false, n, risk) < 0.5:
            self._keep(f"{text}. Real defects have increased. Keep the threshold and look for their cause.")
        elif n >= LOOKS[-1] or e.checks >= s.max_checks:
            if 2 * false > n:
                e.phase, e.why = "setting", f"{text}, so the threshold is probably too low."
            else:
                self._keep(f"{text}. Most alarms are real. Keep the threshold.")

    def _keep(self, why: str) -> None:
        """Keep the threshold, and warn again only if alarms become even more frequent."""
        rate = sum(self._last_alarms()) / len(self._last_alarms())
        self.kept = why
        self.episode = None
        self._held = True
        self._hold(min(0.95, max(self._usual, rate) + 0.1))

    def challenge(self, scores: Iterable[float]) -> Status:
        """Give scores of known defective items, measured again under today's conditions."""
        if self.episode is None:
            raise ValueError("known defects are only needed after a warning")
        self.episode.challenge += self._clean(scores).tolist()
        return self.status()

    # ---- the new threshold

    def recalibrate(self) -> Proposal:
        """Propose a threshold, or say why there should be none. Changes nothing until `apply`."""
        self.proposal = self._propose()
        return self.proposal

    def _propose(self) -> Proposal:
        s, e = self.settings, self.episode
        if e is None:
            return Proposal("refuse", "Nothing shows that the threshold is broken, so there is no reason to move it.")
        if e.phase == "asking":
            return Proposal("wait", "First look at the alarms that were asked for.", checks=e.checks)
        if e.phase == "refused":
            return Proposal("refuse", e.why, checks=e.checks)
        if e.window is None:
            _, wait = self._wanted()
            return Proposal("wait", f"{wait} more items must arrive.", checks=e.checks)
        above, defects, allowed = self._walk()
        found = dict(checks=e.checks, normals_above=above, defects_found=defects)
        if allowed is None:
            return self._refuse("Too many real defects among the recent items to learn what normal looks like.", found)
        if above <= allowed:
            if e.checks >= s.max_checks:
                return self._refuse(f"{s.max_checks} checks were not enough: too many real defects.", found)
            return Proposal("wait", f"Check {allowed + 1 - above} or more of the highest items.", **found)
        last = next(i for i in reversed(self._order()) if not self._labels[i])
        threshold = self._scores[last]
        miss = None
        if e.challenge:
            missed, n = sum(x <= threshold for x in e.challenge), len(e.challenge)
            miss = (rate_low(missed, n, 0.05), rate_high(missed, n, 0.05))
            found["miss_range"] = miss
            if miss[0] > s.max_miss:
                return self._refuse(
                    f"With a safe threshold the detector misses {missed} of {n} known defects. A threshold cannot "
                    "repair this: fix the conditions or retrain, and inspect by hand until then.",
                    found,
                )
        note = "The miss rate is unknown: score some known defects again." if miss is None else (
            f"Between {miss[0]:.0%} and {miss[1]:.0%} of defects like the known ones will be missed."
        )
        return Proposal("apply", note, threshold=threshold, false_alarm_bound=s.limit, **found)

    def _order(self) -> list[str]:
        """The checked part of the window, down to the item that carries the new threshold."""
        out = []
        for i in self.episode.window:
            if i not in self._labels:
                break
            out.append(i)
            normals = sum(not self._labels[j] for j in out)
            allowed = self._allowed(len(out) - normals, len(out))
            if allowed is not None and normals > allowed:
                break
        return out

    def _refuse(self, why: str, found: dict) -> Proposal:
        self.episode.phase, self.episode.why = "refused", why
        return Proposal("refuse", why, **found)

    def apply(self) -> Status:
        """Use the proposed threshold and start watching again."""
        p = self.proposal
        if p is None or p.action != "apply" or self.episode is None:
            raise ValueError("there is no threshold to apply")
        window = [i for i in self.episode.window if not self._labels.get(i, False)]
        self._start(np.array([self._scores[i] for i in window]), p.threshold)
        return self.status()

    # ---- the answer

    def status(self, alarm: bool | None = None) -> Status:
        e = self.episode
        if e is not None:
            check, wait = self._wanted()
            verdict = UNSURE if e.phase == "asking" else BROKEN
            return Status(verdict, e.why, self.threshold, alarm, tuple(check), wait, e.checks)
        if self._held:
            return Status(UNSURE, self.kept, self.threshold, alarm)
        n, hits = len(self._alarms), sum(self._alarms)
        if n and rate_high(hits, n, 1 - self.settings.confidence) <= self._usual:
            return Status(OK, f"{hits} of the last {n} items raised an alarm, as expected.", self.threshold, alarm)
        why = f"{hits} of the last {n} items raised an alarm. This does not yet confirm the threshold; keep watching."
        return Status(UNSURE, why, self.threshold, alarm)
