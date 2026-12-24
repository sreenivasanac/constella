import json
import re
import stat
import threading
from datetime import datetime

import pytest

from constella.providers.jev import Spend
from constella.trace import RunTrace, list_runs, read_trace, writer


def page_data(folder):
    return json.loads(re.search(r'id="data">(.*?)</script>', (folder / "trace.html").read_text(), re.S)[1])


def test_a_run_reads_back(tmp_path):
    with RunTrace(tmp_path, "r1") as t:
        t.step("overview", "See what is there", counts={"items_in": 9, "items_out": 3})
        with t.running("score", "Check", params={"provider": "typesafe"}) as step:
            assert read_trace(t.log)["steps"][-1]["status"] == "running"
            step.spend = Spend(requests=2, input_tokens=100, usd=0.01)
            step.counts = {"items_in": 9}
    got = read_trace(tmp_path / "r1" / "trace.jsonl")
    assert [(s["seq"], s["tool"], s["status"]) for s in got["steps"]] == [(1, "overview", "done"), (2, "score", "done")]
    assert got["steps"][1]["spend"]["usd"] == 0.01 and got["steps"][1]["params"] == {"provider": "typesafe"} and got["steps"][1]["ms"] >= 0
    assert got["run_status"] == "done" and got["ended"] and got["bad_lines"] == 0
    assert page_data(tmp_path / "r1")["steps"] == got["steps"]


def test_failures_name_the_error_type_and_do_not_hide_it(tmp_path):
    with pytest.raises(KeyError), RunTrace(tmp_path, "r") as t:
        with t.running("fetch", "Read links"):
            raise KeyError("private title")
    got = read_trace(tmp_path / "r" / "trace.jsonl")
    assert (got["steps"][0]["status"], got["steps"][0]["error"], got["run_status"], got["error"]) == ("failed", "KeyError", "failed", "KeyError")
    assert "private title" not in (tmp_path / "r" / "trace.jsonl").read_text()


def test_files_are_for_the_owner_only(tmp_path):
    folder = tmp_path / "r"
    folder.mkdir(mode=0o755)
    (folder / "trace.jsonl").touch(0o644)
    RunTrace(tmp_path, "r").end()
    assert [stat.S_IMODE(p.stat().st_mode) for p in (folder, folder / "trace.jsonl", folder / "trace.html")] == [0o700, 0o600, 0o600]
    assert sorted(p.name for p in folder.iterdir()) == ["trace.html", "trace.jsonl"]  # no draft left behind


@pytest.mark.parametrize("run_id", ["", "../x", "a/b", ".hidden", "a" * 81, "a\n", "a b"])
def test_a_run_id_cannot_leave_its_folder(tmp_path, run_id):
    with pytest.raises(ValueError):
        RunTrace(tmp_path, run_id)


def test_a_reason_and_a_tool_name_are_required(tmp_path):
    t = RunTrace(tmp_path, "r")
    for tool, reason in (("score", " "), ("Score it", "x"), ("", "x")):
        with pytest.raises(ValueError):
            t.step(tool, reason)
    t.end()
    t.end()
    with pytest.raises(ValueError, match="ended"):
        t.step("score", "late")


def test_half_written_and_unreadable_lines(tmp_path):
    t = RunTrace(tmp_path, "r")
    t.step("score", "One")
    with t.log.open("a") as f:
        f.write('not json\n[]\n{"kind": "step", "at": "yesterday", "seq": 9}\n{"kind": "step", "seq": 2, "at"')
    got = read_trace(t.log)
    assert len(got["steps"]) == 1 and got["bad_lines"] == 3 and got["partial"]
    again = RunTrace(tmp_path, "r")  # a new writer after a crash
    again.step("score", "Two")
    got = read_trace(t.log)
    assert [s["reason"] for s in got["steps"]] == ["One", "Two"] and got["steps"][-1]["seq"] == 2 and got["bad_lines"] == 4 and not got["partial"]
    assert t.log.read_text().splitlines()[-2].startswith('{"kind": "run_start"')  # on a line of its own, not glued to the broken one


def test_a_step_after_the_end_means_the_run_goes_on(tmp_path):
    RunTrace(tmp_path, "r").end()
    t = RunTrace(tmp_path, "r")
    t.step("score", "More")
    got = read_trace(t.log)
    assert got["ended"] is None and got["run_status"] is None


def test_the_last_sign_of_life_is_when_a_line_was_written(tmp_path, monkeypatch):
    times = iter(f"2026-01-01T00:0{n}:00+00:00" for n in range(9))
    monkeypatch.setattr(writer, "_now", lambda: next(times))
    t = RunTrace(tmp_path, "r")  # 00:00
    with t.running("score", "Long"):  # starts 00:01, logged 00:02
        pass  # logged 00:03
    got = read_trace(t.log)
    assert got["steps"][0]["at"].startswith("2026-01-01T00:01") and got["last"].startswith("2026-01-01T00:03")


def test_the_page_is_written_at_most_every_two_seconds_and_at_the_end(tmp_path, monkeypatch):
    now, writes = [100.0], []
    monkeypatch.setattr(writer.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(writer, "render", lambda trace: writes.append(len(trace["steps"])) or "page")
    t = RunTrace(tmp_path, "r")
    for _ in range(5):
        t.step("score", "x")
    now[0] += 2
    t.step("score", "x")
    t.step("score", "x")
    t.end()
    assert writes == [0, 6, 7]


def test_snippets_go_to_the_page_only(tmp_path):
    with RunTrace(tmp_path, "r") as t:
        t.step("score", "x", item_ids=["7"], snippets={"7": "Bees </script><img src=x>\u2028 at home"})
    assert "Bees" not in t.log.read_text()
    assert page_data(t.folder)["snippets"] == {"7": "Bees </script><img src=x> at home"}
    assert "<img" not in t.page.read_text()


def test_steps_from_several_threads(tmp_path):
    with RunTrace(tmp_path, "r") as t:
        threads = [threading.Thread(target=lambda: [t.step("score", "x" * 200) for _ in range(20)]) for _ in range(8)]
        [x.start() for x in threads]
        [x.join() for x in threads]
    got = read_trace(t.log)
    assert [s["seq"] for s in got["steps"]] == list(range(1, 161)) and got["bad_lines"] == 0


def test_list_runs(tmp_path):
    for name in ("a", "b"):
        with RunTrace(tmp_path, name) as t:
            t.step("score", "x", spend={"usd": 0.25})
    RunTrace(tmp_path, "c")
    runs = {r["run_id"]: r for r in list_runs(tmp_path)}
    assert set(runs) == {"a", "b", "c"} and runs["a"]["usd"] == 0.25 and runs["a"]["status"] == "done" and runs["c"]["status"] == "no end recorded"
    assert datetime.fromisoformat(runs["a"]["last"]) and list_runs(tmp_path / "none") == []


def test_spend_that_is_not_a_number_is_left_out(tmp_path):
    with RunTrace(tmp_path, "r") as trace:
        trace.step("score", "Check", spend={"usd": float("nan"), "input_tokens": float("inf"), "requests": True, "asked": 3})
    assert read_trace(tmp_path / "r" / "trace.jsonl")["steps"][0]["spend"] == {"asked": 3}
