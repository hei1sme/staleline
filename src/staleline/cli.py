"""Command line: staleline demo | start | score | status | check | challenge | recalibrate | log | serve."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from .log import LogError, Session
from .monitor import BROKEN, OK

EXIT = {OK: 0, BROKEN: 1}  # everything else: 2


def read_scores(source: str) -> list[tuple[str | None, float]]:
    """Read `score` or `id,score` lines. A first line without a number is taken as a header."""
    stream = sys.stdin if source == "-" else open(source, encoding="utf-8", newline="")
    with stream:
        rows = [r for r in csv.reader(stream) if r and any(c.strip() for c in r)]
    out = []
    for number, row in enumerate(rows, 1):
        try:
            out.append((row[0].strip() if len(row) > 1 else None, float(row[-1])))
        except ValueError:
            if number > 1:
                raise ValueError(f"{source}, line {number}: {row[-1]!r} is not a number") from None
    if not out:
        raise ValueError(f"{source}: no scores")
    return out


def show(status, as_json: bool) -> int:
    if as_json:
        print(json.dumps(status.as_dict()))
    else:
        print(f"{status.verdict.replace('_', ' ')}: {status.reason}")
        print(f"threshold {status.threshold:.6g}, {status.checks_done} checks done since the warning")
        if status.check:
            print(f"look at {len(status.check)} items: {', '.join(status.check)}")
        if status.wait:
            print(f"wait for {status.wait} more items")
    return EXIT.get(status.verdict, 2)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="staleline", description="Notice when an alarm threshold is no longer valid.")
    p.add_argument("--log", default="staleline.jsonl", help="audit log, also the saved state (default: %(default)s)")
    p.add_argument("--json", action="store_true", help="print JSON")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="replay three bundled streams; no download, a few seconds")
    a = sub.add_parser("start", help="begin a log from scores of normal items")
    a.add_argument("reference", help="CSV file with `score` or `id,score` lines")
    a.add_argument("--threshold", type=float, help="your current threshold (default: 95%% quantile of the reference)")
    a.add_argument("--target", type=float, default=0.05, help="false-alarm rate to aim for")
    a.add_argument("--limit", type=float, default=0.10, help="false-alarm rate that counts as broken")
    a.add_argument("--window", type=int, default=60, help="items used for a new threshold")
    a.add_argument("--max-defects", type=float, default=0.5, help="largest share of real defects you can imagine")
    a = sub.add_parser("score", help="add new scores")
    a.add_argument("file", nargs="?", default="-", help="CSV file, or - for standard input")
    sub.add_parser("status", help="show the verdict; exit code 0 ok, 1 not trustworthy, 2 not enough evidence")
    a = sub.add_parser("check", help="record what a person saw")
    a.add_argument("id")
    a.add_argument("answer", choices=["normal", "defect"])
    a.add_argument("--by", default="", help="who looked")
    a = sub.add_parser("challenge", help="add new scores of items known to be defective")
    a.add_argument("file")
    a = sub.add_parser("recalibrate", help="propose a new threshold, or refuse")
    a.add_argument("--apply", action="store_true", help="use it")
    a.add_argument("--by", default="", help="who decided")
    sub.add_parser("log", help="verify the log and list the decisions")
    a = sub.add_parser("serve", help="web page and JSON service on this computer")
    a.add_argument("--port", type=int, default=8765)
    a.add_argument("--demo", action="store_true", help="play the bundled camera example")
    return p


def run(args) -> int:
    if args.command == "demo":
        from .demo import main as demo

        return demo()
    if args.command == "serve":
        from .server import serve

        return serve(args.log, args.port, args.demo)
    if args.command == "start":
        reference = [s for _, s in read_scores(args.reference)]
        settings = dict(target=args.target, limit=args.limit, window=args.window, max_defects=args.max_defects)
        return show(Session.create(args.log, reference, args.threshold, **settings).status(), args.json)
    if not Path(args.log).exists():
        raise ValueError(f"{args.log} does not exist; begin with `staleline start`")
    session = Session(args.log)
    if args.command == "score":
        session.score_many(read_scores(args.file))
    elif args.command == "check":
        session.check(args.id, args.answer == "defect", args.by)
    elif args.command == "challenge":
        session.challenge([s for _, s in read_scores(args.file)])
    elif args.command == "recalibrate":
        p = session.recalibrate()
        if p.action != "apply" or not args.apply:
            if args.json:
                print(json.dumps(p.as_dict()))
            else:
                print(f"{p.action}: {p.reason}")
                if p.threshold is not None:
                    print(f"new threshold {p.threshold:.6g}")
            return {"apply": 0, "refuse": 1}.get(p.action, 2)
        session.apply(args.by)
    elif args.command == "log":
        for e in session.events:
            if e["event"] not in ("score", "start"):
                print(json.dumps({k: v for k, v in e.items() if k != "before"}))
        print(f"{len(session.events)} events, chain intact")
        return 0
    return show(session.status(), args.json)


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return run(args)
    except (LogError, ValueError, OSError) as error:
        print(f"staleline: {error}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
