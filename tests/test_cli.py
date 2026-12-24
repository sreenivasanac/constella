import json
import sys

import numpy as np
import pytest

from constella import cli, viz
from constella.core.discover import CHARS_PER_TOKEN
from constella.core.groups import drill
from constella.trace import read_trace

from .core.corpus import TOPICS, corpus
from .providers.fakes import fake

TAXONOMY = {
    "categories": [{"stable_id": "c-food", "name": "Food", "description": "Cooking and eating, for example recipes.", "scorable": False}]
    + [{"stable_id": f"c-{t}", "name": t.title(), "description": f"About {t}, for example a post on {t}.", **({"parent_stable_id": "c-food"} if t == "bread" else {})} for t in TOPICS],
    "facets": [{"stable_id": "f-kind", "slug": "kind", "name": "Kind", "description": "What it is.",
                "values": [{"stable_id": "v-note", "slug": "note", "name": "Note", "description": "A short note, for example a tip."}]}],
}


@pytest.fixture
def ws(tmp_path):
    items, vectors = corpus()
    (tmp_path / "items.jsonl").write_text("".join(json.dumps({"id": i.id, "title": i.title, "text": i.text, "meta": i.meta, "sensitive": i.sensitive}) + "\n" for i in items))
    np.save(tmp_path / "v.npy", vectors)
    (tmp_path / "taxonomy.json").write_text(json.dumps(TAXONOMY))
    np.save(tmp_path / "c.npy", np.eye(6, 24, dtype=np.float32))
    cli.main(["embed", str(tmp_path / "items.jsonl"), "-w", str(tmp_path / "ws"), "--vectors", str(tmp_path / "v.npy")])
    return tmp_path / "ws"


@pytest.fixture
def taxonomy(ws, capsys):
    cli.main(["apply-taxonomy", str(ws.parent / "taxonomy.json"), "-w", str(ws), "--vectors", str(ws.parent / "c.npy")])
    return capsys.readouterr().out


def says(name, question, shared):
    """Yes when the text names the category that the question is about. Every item is a note."""
    text = str(question)
    return {"probability": 0.95 if "note" in text.split("?")[0] or any(f"/{t.title()}" in text or f'"{t.title()}"' in text for t in TOPICS if f"about {t}" in str(shared)) else 0.1}


@pytest.fixture
def api(monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "Jev", lambda provider: fake(provider, says, calls))
    return calls


def test_the_whole_flow(ws, taxonomy, api, capsys):
    assert "c-chess  Chess  nearest_items=12" in taxonomy and "Food/Bread" in taxonomy
    cli.main(["overview", "-w", str(ws)])
    out = capsys.readouterr().out
    assert out.startswith("60 items in 8 groups") and "closest=Chess" in out and "zanzibar" not in out and "mallory" not in out

    cli.main(["score", "-w", str(ws), "--reason", "First pass"])
    out = capsys.readouterr().out
    assert "placed=59" in out and "unscored=1" in out and "Food/Bread=11" in out and "kind/note=59" in out and "1 sensitive items were not sent" in out
    assert "zanzibar" not in json.dumps(api)
    sent = len(api)

    cli.main(["export", "-w", str(ws)])
    rows = {r["id"]: r for r in map(json.loads, capsys.readouterr().out.splitlines())}
    assert rows["bread-1"] == {"id": "bread-1", "title": "Bread 1", "disposition": "placed", "primary": "Food/Bread", "p": 0.95, "secondary": None, "others": [], "facets": {"kind": ["note"]}}
    assert rows["bread-0"]["disposition"] == "unscored" and rows["bread-0"]["primary"] is None

    cli.main(["overview", "-w", str(ws), "--pending"])
    assert capsys.readouterr().out.startswith("1 items in 1 groups")
    cli.main(["score", "-w", str(ws)])
    assert len(api) == sent and "asked=0" in capsys.readouterr().out  # paid for once

    cli.main(["trace", "--list", "-w", str(ws)])
    listed = capsys.readouterr().out.splitlines()
    assert len(listed) == 2 and all(line.endswith("done") for line in listed)
    log = read_trace(ws / "runs" / listed[1].split()[0] / "trace.jsonl")
    assert [s["tool"] for s in log["steps"]] == ["shortlist", "score", "assign"] and log["steps"][1]["reason"] == "First pass"
    assert "bread-0" not in log["steps"][1]["item_ids"] and log["steps"][1]["counts"]["withheld"] == 1


def test_overview_stays_under_the_token_cap(ws, capsys):
    capsys.readouterr()
    for tokens in (4000, 300):
        cli.main(["overview", "-w", str(ws), "--max-tokens", str(tokens)])
        assert len(capsys.readouterr().out) <= tokens * CHARS_PER_TOKEN + 1


def test_a_group_can_be_grouped_again(ws, capsys):
    cli.main(["overview", "-w", str(ws), "--group", "0"])
    assert "g0.0  n=" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no group '99'"):
        cli.main(["overview", "-w", str(ws), "--group", "99"])


def test_a_group_of_a_group_can_be_shown(ws, capsys):
    items, vectors = corpus()
    size = drill(vectors, [i.id for i in items], "0.0").size
    capsys.readouterr()
    cli.main(["overview", "-w", str(ws), "--group", "0.0"])
    out = capsys.readouterr().out
    assert out.startswith(f"{size} items in ") and "g0.0.0  n=" in out


def test_score_refuses_to_pass_the_limit_before_sending(ws, taxonomy, api):
    with pytest.raises(SystemExit, match="--max-usd"):
        cli.main(["score", "-w", str(ws), "--max-usd", "0.000001"])
    assert api == [] and not (ws / "assignments.jsonl").exists()


def test_a_sample_saves_no_assignments(ws, taxonomy, api, capsys):
    cli.main(["score", "-w", str(ws), "--sample", "5"])
    assert "items=5" in capsys.readouterr().out and not (ws / "assignments.jsonl").exists()


def test_sensitive_items_are_not_embedded_in_the_cloud(ws, monkeypatch):
    monkeypatch.setattr(cli, "embed_texts", lambda *a: pytest.fail("sent"))
    with pytest.raises(SystemExit, match="1 items are marked sensitive"):
        cli.main(["embed", str(ws.parent / "items.jsonl"), "-w", str(ws.parent / "other")])
    assert not (ws.parent / "other").exists()


def test_mistakes_in_files_are_explained(ws, tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"categories": [{"stable_id": "a", "name": "A", "description": ""}]}))
    with pytest.raises(SystemExit, match="description"):
        cli.main(["apply-taxonomy", str(bad), "-w", str(ws)])
    np.save(tmp_path / "short.npy", np.eye(2, 24))
    with pytest.raises(SystemExit, match="expected 6 vectors"):
        cli.main(["apply-taxonomy", str(tmp_path / "taxonomy.json"), "-w", str(ws), "--vectors", str(tmp_path / "short.npy")])
    with pytest.raises(SystemExit, match="apply-taxonomy first"):
        cli.main(["score", "-w", str(ws)])


def test_the_map_names_what_to_install(ws, monkeypatch):
    monkeypatch.setitem(sys.modules, "umap", None)
    with pytest.raises(SystemExit) as stop:
        cli.main(["render", "-w", str(ws)])
    assert str(stop.value) == viz.INSTALL_HINT and "uv sync --extra viz" in viz.INSTALL_HINT


def test_new_vectors_put_the_old_category_vectors_out_of_use(ws, taxonomy, api):
    cli.main(["embed", str(ws.parent / "items.jsonl"), "-w", str(ws), "--vectors", str(ws.parent / "v.npy")])
    for command in (["overview"], ["score"]):
        with pytest.raises(SystemExit, match="apply-taxonomy"):
            cli.main([*command, "-w", str(ws)])
    assert not api
    cli.main(["apply-taxonomy", str(ws.parent / "taxonomy.json"), "-w", str(ws), "--vectors", str(ws.parent / "c.npy")])
    cli.main(["overview", "-w", str(ws)])


def test_export_needs_no_category_vectors(ws, taxonomy, api, capsys):
    cli.main(["score", "-w", str(ws)])
    cli.main(["embed", str(ws.parent / "items.jsonl"), "-w", str(ws), "--vectors", str(ws.parent / "v.npy")])
    capsys.readouterr()
    cli.main(["export", "-w", str(ws)])
    assert '"primary": "Food/Bread"' in capsys.readouterr().out
