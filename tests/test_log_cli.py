import json

import numpy as np
import pytest
from helpers import stream

from staleline.cli import main
from staleline.log import LogError, Session


@pytest.fixture
def shifted(tmp_path):
    rng = np.random.default_rng(0)
    session = Session.create(tmp_path / "a.jsonl", rng.normal(size=100))
    x, bad = stream(rng, 80, 0.05, 3)
    truth = {str(i): b for i, b in enumerate(bad)}
    session.score_many((None, v) for v in x)
    while ids := session.status().check:
        for i in ids:
            session.check(i, truth[i], by="test")
    return session


def test_reading_the_log_again_gives_the_same_monitor(shifted):
    assert shifted.recalibrate().action == "apply"
    shifted.apply(by="test")
    again = Session(shifted.path)
    assert again.monitor.threshold == shifted.monitor.threshold
    assert again.status() == shifted.status()
    assert {e["event"] for e in again.events} >= {"start", "score", "check", "verdict", "proposal", "apply"}


def test_a_changed_line_is_noticed(shifted):
    lines = shifted.path.read_text().splitlines()
    lines[3] = lines[3].replace('"score": ', '"score": 1')
    shifted.path.write_text("\n".join(lines) + "\n")
    with pytest.raises(LogError, match="line 5"):
        Session(shifted.path)


def test_a_log_is_never_overwritten(shifted):
    with pytest.raises(FileExistsError):
        Session.create(shifted.path, range(30))


def test_an_invalid_step_writes_nothing(shifted):
    before = shifted.path.read_text()
    with pytest.raises(ValueError):
        shifted.check("nobody asked", True)
    assert shifted.path.read_text() == before


def test_scores_before_a_bad_one_are_kept(shifted):
    n = shifted.monitor.seen
    with pytest.raises(ValueError):
        shifted.score_many([(None, 1.0), (None, float("nan")), (None, 1.0)])
    assert Session(shifted.path).monitor.seen == n + 1


def test_command_line_from_start_to_new_threshold(tmp_path, capsys):
    rng = np.random.default_rng(0)
    (tmp_path / "ref.csv").write_text("score\n" + "\n".join(map(str, rng.normal(size=100))))
    (tmp_path / "new.csv").write_text("id,score\n" + "\n".join(f"p{i},{v}" for i, v in enumerate(rng.normal(3, 1, 80))))
    log = ["--log", str(tmp_path / "log.jsonl"), "--json"]
    assert main([*log, "start", str(tmp_path / "ref.csv")]) == 2
    main([*log, "score", str(tmp_path / "new.csv")])
    while ids := json.loads(capsys.readouterr().out.splitlines()[-1])["check"]:
        main([*log, "check", ids[0], "normal"])
    assert main([*log, "status"]) == 1
    assert main([*log, "recalibrate"]) == 0
    main([*log, "recalibrate", "--apply"])
    capsys.readouterr()
    assert main([*log, "log"]) == 0
    assert "chain intact" in capsys.readouterr().out


def test_command_line_explains_errors(tmp_path, capsys):
    assert main(["--log", str(tmp_path / "no.jsonl"), "status"]) == 3
    (tmp_path / "bad.csv").write_text("score\n1\nx\n")
    assert main(["--log", str(tmp_path / "x.jsonl"), "start", str(tmp_path / "bad.csv")]) == 3
    assert "line 3" in capsys.readouterr().err


