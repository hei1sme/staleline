"""A small web page and JSON service, for one computer. Standard library only.

GET  /api/state                    verdict, open questions, recent scores and decisions
POST /api/score        {"id", "score"} or {"items": [[id, score], ...]}
POST /api/check        {"id", "defect", "by"}
POST /api/challenge    {"scores": [...]}
POST /api/recalibrate  {}
POST /api/apply        {"by"}
"""

from __future__ import annotations

import json
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from urllib.parse import unquote, urlparse

from .log import Session

LIMIT = 1_000_000  # largest request body in bytes


class App:
    """The session, one lock around it, and the example player if there is one."""

    def __init__(self, session: Session, player=None):
        self.session, self.player, self.lock = session, player, threading.Lock()

    def state(self) -> dict:
        m = self.session.monitor
        items = list(m._items)[-300:]
        first = m.seen - len(items)
        shown = ("check", "verdict", "proposal", "apply")
        out = {
            **m.status().as_dict(),
            "phase": m.episode.phase if m.episode else None,
            "seen": m.seen,
            "first": first,
            "scores": [round(s, 5) for _, s in items],
            "answers": {str(first + n): m._labels[i] for n, (i, _) in enumerate(items) if i in m._labels},
            "proposal": m.proposal.as_dict() if m.proposal else None,
            "history": [e for e in self.session.events if e["event"] in shown][-40:],
            "example": self.player.state() if self.player else None,
        }
        out["thresholds"] = self.thresholds()
        return out

    def thresholds(self) -> list[list[float]]:
        """Threshold and the item from which it was used."""
        out, n = [], 0
        for e in self.session.events:
            if e["event"] == "score":
                n += 1
            elif e["event"] in ("start", "apply"):
                out.append([n, e["threshold"]])
        return out

    def post(self, action: str, body: dict) -> dict:
        s = self.session
        if action == "score":
            s.score_many([(i, x) for i, x in body["items"]] if "items" in body else [(body.get("id"), body["score"])])
        elif action == "check":
            if not isinstance(body["defect"], bool):
                raise ValueError("defect must be true or false")
            s.check(body["id"], body["defect"], str(body.get("by", "")))
        elif action == "challenge":
            s.challenge(body["scores"])
        elif action == "recalibrate":
            s.recalibrate()
        elif action == "apply":
            s.apply(str(body.get("by", "")))
        elif action == "example" and self.player:
            self.player.act(self, body)
        else:
            raise KeyError(action)
        return self.state()


def handler(app: App, port: int):
    page = resources.files(__package__).joinpath("page.html").read_bytes()
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        def send(self, code: int, body: bytes, kind: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def answer(self, code: int, data: dict) -> None:
            self.send(code, json.dumps(data).encode())

        def local(self) -> bool:
            """Only pages from this address may talk to the service, so other web sites cannot."""
            origin = self.headers.get("Origin")
            if self.headers.get("Host") in hosts and (origin is None or urlparse(origin).netloc in hosts):
                return True
            self.answer(403, {"error": "open the page through localhost"})
            return False

        def do_GET(self) -> None:
            if not self.local():
                return
            path = unquote(urlparse(self.path).path)
            if path == "/":
                self.send(200, page, "text/html; charset=utf-8")
            elif path == "/api/state":
                with app.lock:
                    self.answer(200, app.state())
            elif path.startswith("/image/") and app.player and (data := app.player.image(path[7:])):
                self.send(200, data, "image/jpeg")
            else:
                self.answer(404, {"error": "not found"})

        def do_POST(self) -> None:
            if not self.local():
                return
            size = int(self.headers.get("Content-Length") or 0)
            if self.headers.get("Content-Type", "").split(";")[0] != "application/json" or not 0 < size <= LIMIT:
                self.answer(400, {"error": "send a JSON body"})
                return
            try:
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict):
                    raise ValueError("send a JSON object")
                with app.lock:
                    self.answer(200, app.post(self.path.removeprefix("/api/"), body))
            except KeyError as error:
                self.answer(400, {"error": f"missing or unknown: {error.args[0]}"})
            except (ValueError, TypeError) as error:
                self.answer(400, {"error": str(error)})

        def log_message(self, *args) -> None:
            pass

    return Handler


def serve(log: str, port: int, example: bool = False) -> int:
    player = None
    if example:
        from .demo import Player

        player = Player()
        session = player.session(Path(tempfile.mkdtemp(prefix="staleline-")) / "example.jsonl")
    elif Path(log).exists():
        session = Session(log)
    else:
        raise ValueError(f"{log} does not exist; begin with `staleline start` or try `staleline serve --demo`")
    server = ThreadingHTTPServer(("127.0.0.1", port), None)
    server.RequestHandlerClass = handler(App(session, player), server.server_port)
    print(f"staleline is running at http://localhost:{server.server_port} (stop with Ctrl+C)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0
