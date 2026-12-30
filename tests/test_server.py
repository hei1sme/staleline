import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from staleline.log import Session
from staleline.server import App, handler


@pytest.fixture
def service(tmp_path):
    app = App(Session.create(tmp_path / "log.jsonl", np.random.default_rng(0).normal(size=100)))
    server = ThreadingHTTPServer(("127.0.0.1", 0), None)
    server.RequestHandlerClass = handler(app, server.server_port)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def call(url, body=None, **headers):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data, {"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(request, timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def test_scores_checks_and_state(service):
    items = [[f"p{i}", float(v)] for i, v in enumerate(np.random.default_rng(1).normal(3, 1, 15))]
    code, body = call(service + "/api/score", {"items": items})
    state = json.loads(body)
    assert code == 200 and state["seen"] == 15 and state["check"]
    code, body = call(service + "/api/check", {"id": state["check"][0], "defect": False})
    assert code == 200 and json.loads(body)["checks_done"] == 1
    assert json.loads(call(service + "/api/state")[1])["seen"] == 15
    assert b"<title>staleline</title>" in call(service + "/")[1]


@pytest.mark.parametrize(
    "path,body",
    [("score", {}), ("score", {"score": "x"}), ("score", {"score": None}), ("check", {"id": "1", "defect": "no"}),
     ("apply", {}), ("example", {"items": 1}), ("nothing", {}), ("score", [1])],
)  # fmt: skip
def test_bad_requests_get_an_answer(service, path, body):
    code, answer = call(f"{service}/api/{path}", body)
    assert code == 400 and json.loads(answer)["error"]


def test_other_web_sites_are_refused(service):
    assert call(service + "/api/score", {"score": 1}, Origin="https://example.com")[0] == 403
    assert call(service + "/api/state", Host="example.com")[0] == 403
    assert call(service + "/image/../../etc/passwd")[0] == 404
