"""experiments/check_private_data.py on a throwaway repository and an invented snapshot."""

import json
import subprocess

import numpy as np
import pytest

from experiments import check_private_data as check

# Both groups use "zebra" and "crossing", so only the pair sets the first one apart
ROWS = [
    {"id": n, "url": f"https://www.example.com/post/{n}", "title": f"Invented heading number {n}", "text": "zebra crossing" if n < 10 else "crossing quartz zebra clock"}
    for n in range(20)
]


@pytest.fixture
def repo(tmp_path, monkeypatch):
    snapshot = tmp_path / "private" / "kosha_snapshot"
    snapshot.mkdir(parents=True)
    (snapshot / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ROWS))
    np.save(snapshot / "vectors.npy", np.eye(2, 8, dtype=np.float32)[[0] * 10 + [1] * 10])
    (tmp_path / "private/dom").mkdir()
    (tmp_path / "private/dom/pages.json").write_text("[]")
    monkeypatch.setattr(check, "PRIVATE", tmp_path / "private")
    monkeypatch.setattr(check, "SNAPSHOT", snapshot)
    monkeypatch.setattr(check, "GROUP_SIZES", (2,))

    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.chdir(root)
    # nothing of the person's own git settings: no signing, no hooks
    for name, value in {"GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null", "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
                        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com"}.items():
        monkeypatch.setenv(name, value)
    git("init", "-q", "-b", "base")
    commit("notes.md", "An ordinary first line\n")
    git("checkout", "-q", "-b", "work")
    return root


def git(*args):
    subprocess.run(["git", *args], check=True, capture_output=True)


def commit(name, text, message="Change"):
    with open(name, "w") as f:
        f.write(text)
    git("add", name)
    git("commit", "-q", "-m", message)


def run(monkeypatch):
    monkeypatch.setattr("sys.argv", ["check_private_data.py", "base"])
    check.main()


def test_ordinary_text_passes(repo, monkeypatch, capsys):
    commit("notes.md", "A clock and a zebra, 7988 items\n")
    run(monkeypatch)
    assert "links: 0 of 20" in capsys.readouterr().out


@pytest.mark.parametrize("text", ["see https://example.com/post/3 for it\n", "It said: invented HEADING, number 4!\n", "a zebra crossing\n"], ids=["link", "title", "term"])
def test_private_text_fails_wherever_it_is(repo, monkeypatch, text):
    (repo / "notes.md").write_text(text)
    with pytest.raises(SystemExit, match="private data found"):  # in the working tree
        run(monkeypatch)
    git("add", "notes.md")
    (repo / "notes.md").write_text("clean\n")
    with pytest.raises(SystemExit, match="private data found"):  # in the index only
        run(monkeypatch)
    git("commit", "-q", "-m", "Add")
    commit("notes.md", "clean\n")
    with pytest.raises(SystemExit, match="private data found"):  # in an earlier commit that a later one undid
        run(monkeypatch)


def test_a_commit_message_counts(repo, monkeypatch):
    commit("notes.md", "clean\n", message="Add Invented heading number 5")
    with pytest.raises(SystemExit, match="private data found"):
        run(monkeypatch)


def test_what_the_base_already_held_does_not_count(repo, monkeypatch):
    git("checkout", "-q", "base")
    commit("old.md", "Invented heading number 6\n")
    git("checkout", "-q", "-B", "work")
    commit("notes.md", "clean\n")
    run(monkeypatch)
