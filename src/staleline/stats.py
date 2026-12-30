"""The few statistics staleline needs. Each one answers a plain question."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy.stats import beta, binom


@lru_cache(maxsize=20_000)
def rate_low(hits: int, n: int, miss: float) -> float:
    """Lower bound for a rate after `hits` in `n` tries, wrong with probability `miss` (Clopper-Pearson)."""
    return 0.0 if hits == 0 else float(beta.ppf(miss, hits, n - hits + 1))


@lru_cache(maxsize=20_000)
def rate_high(hits: int, n: int, miss: float) -> float:
    """Upper bound for a rate after `hits` in `n` tries, wrong with probability `miss`."""
    return 1.0 if hits >= n else float(beta.ppf(1 - miss, hits + 1, n - hits))


def normals_needed(limit: float, confidence: float) -> int:
    """How many random normal items are needed before any threshold can be backed (Wilks, 1941)."""
    return math.ceil(math.log(1 - confidence) / math.log(1 - limit))


@lru_cache(maxsize=20_000)
def allowed_above(n: int, limit: float, confidence: float, target: float) -> int | None:
    """How many of `n` normal items may lie above the new threshold. None: `n` is too small.

    Put the threshold on the (k+1)-th highest of n normal scores. Its false-alarm rate is above `limit` with
    probability P(Binomial(n, limit) <= k). We take the largest k that keeps this at or below 1 - confidence,
    but never so many that the expected rate, (k+1)/(n+1), is above `target`.
    """
    if n < 1:
        return None
    k = int(binom.ppf(1 - confidence, n, limit))
    while k >= 0 and binom.cdf(k, n, limit) > 1 - confidence:
        k -= 1
    if k < 0:
        return None
    return max(0, min(k, math.floor(target * (n + 1)) - 1))


class RateAlarm:
    """Notices that a yes/no rate has risen above `null`, one item at a time.

    For several possible higher rates it keeps a bet that grows when "yes" comes too often, and restarts a bet
    that has fallen below 1. The mean of the bets is an e-detector (Shin, Ramdas and Rinaldo, 2024): if every
    item says "yes" with probability at most `null`, given the past, the mean number of items until the value
    reaches `bar` is at least `bar`.
    """

    def __init__(self, null: float, higher: tuple[float, ...], bar: float, first: int = 0):
        if not 0 < null < 1:
            raise ValueError("null must lie between 0 and 1")
        rates = np.array([r for r in higher if r > null] or [(1 + null) / 2])
        self.null, self.bar = null, bar
        self._yes, self._no = np.log(rates / null), np.log((1 - rates) / (1 - null))
        self.n = first  # position of the next item in the stream
        self._bets = np.zeros(len(self._yes))
        self._starts = np.full(len(self._yes), first)

    @property
    def value(self) -> float:
        return float(np.exp(np.minimum(self._bets, 700)).mean())

    @property
    def fired(self) -> bool:
        return self.value >= self.bar

    @property
    def start(self) -> int:
        """Position where the strongest bet began: an estimate of when the change happened."""
        return int(self._starts[int(np.argmax(self._bets))])

    def update(self, yes: bool) -> bool:
        restart = self._bets < 0
        self._bets[restart] = 0.0
        self._starts[restart] = self.n
        self._bets = self._bets + (self._yes if yes else self._no)
        self.n += 1
        return self.fired
