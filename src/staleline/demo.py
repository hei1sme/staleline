"""Bundled examples: real scores, and small product images for the web page. `bench/make_example.py` builds them."""

from __future__ import annotations

import gzip
import io
import json
import random
import zipfile
from importlib import resources
from pathlib import Path

from .log import Session
from .monitor import Monitor

FOLDER = resources.files(__package__).joinpath("example")


def streams() -> dict:
    return json.loads(gzip.decompress(FOLDER.joinpath("streams.json.gz").read_bytes()))


def replay(example: dict) -> list[str]:
    """Play one stream. The true labels stand in for the person who looks."""
    m = Monitor(example["reference"], seed=1)
    truth, out, n = {}, [], 0
    start = m.threshold

    def rates(threshold):
        after = example["stream"][example["change"] :]
        normal = [s for s, bad in after if not bad]
        bad = [s for s, bad in after if bad] + example["known"]
        return sum(s > threshold for s in normal) / len(normal), sum(s <= threshold for s in bad) / len(bad)

    warned = held = False
    for n, (score, bad) in enumerate(example["stream"], 1):
        m.update(score, str(n))
        truth[str(n)] = bool(bad)
        if m.episode and not warned:
            warned = True
            out.append(f"item {n}: {m.status().verdict.replace('_', ' ')}. {m.status().reason}")
        while m.episode and (ids := m.status().check):
            for i in ids:
                m.check(i, truth[i])
            if m.episode is None or m.episode.phase == "setting":
                shown = m.status()
                if not held and shown.reason not in out[-1]:
                    out.append(f"item {n}: {shown.verdict.replace('_', ' ')}. {shown.reason}")
                    held = True
        if m.episode and m.episode.phase == "setting" and m.episode.window:
            m.challenge(example["known"])
            p = m.recalibrate()
            checks = f"after {p.checks} human checks"
            if p.action == "apply":
                m.apply()
                out.append(f"item {n}: new threshold {p.threshold:.3g} {checks} (was {start:.3g}). {p.reason}")
                a, b = rates(start), rates(p.threshold)
                out.append(f"normal items that raise an alarm: {a[0]:.0%} before, {b[0]:.0%} after")
                out.append(f"defects that are missed: {a[1]:.0%} before, {b[1]:.0%} after")
            else:
                out.append(f"item {n}: no new threshold, {checks}. {p.reason}")
            break
    if not warned:
        out.append(f"{n} items: {m.status().verdict.replace('_', ' ')}. {m.status().reason}")
    return out


def main() -> int:
    for example in streams().values():
        print(f"\n{example['title']}\n{'-' * len(example['title'])}")
        print(f"(the change happens after item {example['change']})")
        for line in replay(example):
            print(f"  {line}")
    print("\nTo look at the images yourself: staleline serve --demo")
    return 0


class Player:
    """Feeds the web page with images of circuit boards. Images repeat after a while."""

    def __init__(self):
        self.data = json.loads(gzip.decompress(FOLDER.joinpath("camera.json.gz").read_bytes()))
        self.images = zipfile.ZipFile(io.BytesIO(FOLDER.joinpath("camera.zip").read_bytes()))
        self.names = set(self.images.namelist())
        self.random = random.Random()
        self.light, self.defects = "none", 0.02
        self.decks: dict[tuple[str, str], list[str]] = {}
        self.shown: dict[str, str] = {}  # item: light under which it was scored

    def session(self, path: Path) -> Session:
        return Session.create(path, self.data["reference"], self.data["threshold"])

    def draw(self) -> tuple[str, float]:
        label = "defect" if self.random.random() < self.defects else "normal"
        deck = self.decks.setdefault((label, self.light), [])
        if not deck:
            deck += self.data["scores"][label]
            self.random.shuffle(deck)
        name = deck.pop()
        item = f"{len(self.shown)}-{label[0]}-{name}"
        self.shown[item] = self.light
        return item, self.data["scores"][label][name][self.light]

    def act(self, app, body: dict) -> None:
        if "light" in body:
            if body["light"] not in ("none", self.data["change"]):
                raise ValueError("unknown light")
            self.light = body["light"]
        if "defects" in body:
            self.defects = min(0.9, max(0.0, float(body["defects"])))
        for _ in range(min(50, int(body.get("items", 0)))):
            item, score = self.draw()
            app.session.score(score, item)
        m = app.session.monitor
        if body.get("known") and m.episode:
            known = self.data["scores"]["defect"]
            names = self.random.sample(sorted(known), 10)
            app.session.challenge([known[n][self.light] for n in names])

    def image(self, name: str) -> bytes | None:
        name = name.split("-", 2)[-1] + ".jpg"
        return self.images.read(name) if name in self.names else None

    def state(self) -> dict:
        return {"light": self.light, "defects": self.defects, "change": self.data["change"], "lights": self.shown}
