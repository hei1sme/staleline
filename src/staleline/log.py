"""The audit log: one JSON line per event, each with the hash of the line before it.

The log is the only state on disk. Reading it again rebuilds the monitor, so what the log says is what happened.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

from .monitor import Monitor, Proposal, Status

INPUTS = {"start", "score", "check", "challenge", "recalibrate", "apply"}


class LogError(ValueError):
    pass


def _digest(line: str) -> str:
    return hashlib.sha256(line.encode()).hexdigest()[:16]


class Session:
    """A monitor whose every step is written to a file."""

    def __init__(self, path: str | Path):
        """Open an existing log."""
        self.path = Path(path)
        self._last = ""
        self._verdict = None
        self.monitor: Monitor | None = None
        self.events: list[dict] = []
        for number, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
            try:
                event = json.loads(line)
                if event["before"] != self._last:
                    raise LogError
            except (LogError, KeyError, TypeError, json.JSONDecodeError):
                raise LogError(f"{self.path}, line {number}: the log was changed or is damaged") from None
            self._last = _digest(line)
            self.events.append(event)
            if event["event"] in INPUTS:
                self._do(event)
            elif event["event"] == "verdict":
                self._verdict = (event["verdict"], event["reason"])
        if self.monitor is None:
            raise LogError(f"{self.path} has no start")

    @classmethod
    def create(cls, path: str | Path, reference, threshold=None, **settings) -> Session:
        monitor = Monitor(reference, threshold, **settings)  # refuses bad input before a file exists
        event = {
            "event": "start",
            "reference": [float(x) for x in reference],
            "threshold": monitor.threshold,
            "settings": settings,
        }
        self = cls.__new__(cls)
        self.path, self._last, self._verdict, self.monitor, self.events = Path(path), "", None, monitor, []
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.open("x").close()  # never overwrite a log
        self._write([event])
        return self

    def _write(self, events: list[dict]) -> None:
        now = datetime.now(UTC).isoformat(timespec="seconds")
        lines = []
        for event in events:
            event = {**event, "time": now, "before": self._last}
            line = json.dumps(event, ensure_ascii=False, allow_nan=False)
            self._last = _digest(line)
            self.events.append(event)
            lines.append(line + "\n")
        with self.path.open("a", encoding="utf-8") as f:
            f.writelines(lines)
            f.flush()
            os.fsync(f.fileno())

    def _do(self, event: dict) -> Status | Proposal:
        """Carry out one event on the monitor."""
        kind, m = event["event"], self.monitor
        if kind == "start":
            self.monitor = Monitor(event["reference"], event["threshold"], **event["settings"])
            return self.monitor.status()
        if kind == "score":
            return m.update(event["score"], event["id"])
        if kind == "check":
            return m.check(event["id"], event["defect"])
        if kind == "challenge":
            return m.challenge(event["scores"])
        if kind == "recalibrate":
            return m.recalibrate()
        return m.apply()

    def _step(self, event: dict) -> Status | Proposal:
        result, out = self._events(event)
        self._write(out)
        return result

    def _events(self, event: dict) -> tuple[Status | Proposal, list[dict]]:
        result = self._do(event)  # an invalid step raises here, before anything is written
        out = [event]
        status = self.monitor.status()
        if isinstance(result, Proposal):
            out.append({"event": "proposal", **result.as_dict()})
        if (status.verdict, status.reason) != self._verdict and self._news(status):
            self._verdict = (status.verdict, status.reason)
            out.append({"event": "verdict", "verdict": status.verdict, "reason": status.reason})
        return result, out

    def _news(self, status: Status) -> bool:
        """Counts inside an unchanged `ok` or start-up message are not news."""
        quiet = self.monitor.episode is None and not self.monitor.holding
        return not quiet or self._verdict is None or self._verdict[0] != status.verdict

    def score(self, score: float, id: str | None = None) -> Status:
        return self.score_many([(id, score)])

    def score_many(self, items: Iterable[tuple[str | None, float]]) -> Status:
        """Add several scores and write them together. Stops at the first bad one, after saving those before it."""
        out, status = [], self.status()
        try:
            for id, score in items:
                id = str(self.monitor.seen) if id is None else str(id)
                status, events = self._events({"event": "score", "id": id, "score": float(score)})
                out += events
        finally:
            self._write(out)
        return status

    def check(self, id: str, defect: bool, by: str = "") -> Status:
        return self._step({"event": "check", "id": str(id), "defect": bool(defect), "by": by})

    def challenge(self, scores) -> Status:
        return self._step({"event": "challenge", "scores": [float(x) for x in scores]})

    def recalibrate(self) -> Proposal:
        return self._step({"event": "recalibrate"})

    def apply(self, by: str = "") -> Status:
        return self._step({"event": "apply", "threshold": getattr(self.monitor.proposal, "threshold", None), "by": by})

    def status(self) -> Status:
        return self.monitor.status()
