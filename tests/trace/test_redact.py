import json
import re
import time

import pytest
from hypothesis import given
from hypothesis import strategies as st

from constella.trace.redact import MAX_IDS, MAX_REASON_INPUT, REASON_CHARS, Redactor, redact_reason
from constella.trace.writer import RunTrace

SECRETS = [
    "sk-proj-abcdefghijklmnop1234", "ghp_abcdefghijklmnopqrstuvwxyz012345", "AIzaSyA1234567890abcdefghijk", "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.abc",
    "AKIAIOSFODNN7EXAMPLE", "Bearer abc.def-ghi_jkl", "api_key=hunter2", "password: hunter2", "the password is hunter2", "a94a8fe5ccb19ba61c4c0873d391e987982fbbd3",
    "https://example.com/private?q=me", "www.example.com/me", "example.com/u/jane", "jane.doe@example.com", "postgres://bob:pw@db.internal/x", "jane:pw@example.com/x",
]


@pytest.mark.parametrize("secret", SECRETS)
def test_a_private_string_in_a_reason_is_replaced(secret):
    out = redact_reason(f"Checked {secret} because it was new")
    assert out.startswith("Checked ") and out.endswith("because it was new")
    for piece in ("hunter2", "example", "jane", "bob", "abcdefgh", "abc.def", "a94a8", "eyJ", "AKIA", "AIza", "db.internal"):
        assert piece not in out


def test_ordinary_reasons_are_left_alone():
    text = "Re-check 1,204 items at 0.80 after the split of AI/Agents; Asia-Pacific skateboarding stays, e.g. in v1.2 (step 3)."
    assert redact_reason(text) == text


@given(st.text(max_size=280), st.sampled_from(SECRETS[:5]))
def test_a_secret_never_survives_the_cut(before, secret):
    out = redact_reason(f"{before} {secret}")
    assert len(out) <= REASON_CHARS and secret[:12] not in out.removeprefix(" ".join(before.split()))


@given(st.recursive(st.none() | st.booleans() | st.integers() | st.floats() | st.text(), lambda c: st.lists(c, max_size=4) | st.dictionaries(st.text(), c, max_size=4), max_leaves=15))
def test_text_under_an_unknown_key_never_passes(value):
    def strings(v):
        if isinstance(v, str):
            yield v
        elif isinstance(v, dict):
            for k, x in v.items():
                yield from (k, *strings(x))
        elif isinstance(v, list):
            for x in v:
                yield from strings(x)

    out = Redactor(b"salt").mapping({"note": value})
    json.dumps(out, allow_nan=False)
    allowed = {"note", "chars", "hash", "first", "total", "type", "dict", "list", "nan", "inf", "-inf"}
    given_text = {s for s in strings(value) if len(s) > 3 and not s.isascii() or " " in s} - allowed
    assert not given_text & set(strings(out))


def test_known_keys_keep_names_only():
    r = Redactor(b"salt")
    assert r.mapping({"provider": "fastino", "model": "fastino/GLiDE", "accept": 0.8, "dry_run": True}) == {"provider": "fastino", "model": "fastino/GLiDE", "accept": 0.8, "dry_run": True}
    hidden = r.mapping({"model": "https://me.example/v1", "status": "x" * 81, "query": "my secret plan", "My Label/Path": 3})
    assert "secret plan" not in str(hidden) and "me.example" not in str(hidden) and "My Label" not in str(hidden)
    assert hidden["query"]["chars"] == 14 and list(hidden.values())[-1] == 3
    assert r.hash("a") == r.hash("a") != Redactor(b"other").hash("a")


def test_planted_private_text_reaches_neither_file(tmp_path):
    planted = [*SECRETS, "Dear diary, the merger is off"]
    with RunTrace(tmp_path, "run") as t:
        for text in planted:
            t.step("score", f"Look at {text}" if text in SECRETS else "Look", params={"query": text, "model": text, text: 1, "deep": {"x": [text]}}, counts={text: 2}, item_ids=[text, "42"])
        with pytest.raises(RuntimeError), t.running("fetch", "Read") as step:
            step.item_ids = [text]
            raise RuntimeError(text)
    for name in ("trace.jsonl", "trace.html"):
        data = (tmp_path / "run" / name).read_text()
        for piece in ("hunter2", "example.com", "jane", "bob:", "sk-proj", "ghp_", "AIzaSy", "eyJ", "AKIA", "a94a8fe5", "diary", "merger"):
            assert piece not in data, (name, piece)
        assert '"42"' in data and "RuntimeError" in data


def test_ids_are_capped_with_their_total(tmp_path):
    with RunTrace(tmp_path, "run") as t:
        t.step("score", "Many", item_ids=range(300))
    line = json.loads((tmp_path / "run" / "trace.jsonl").read_text().splitlines()[1])
    assert len(line["item_ids"]) == MAX_IDS and line["items_total"] == 300


def test_a_page_pasted_as_a_reason_is_cut_before_it_is_searched():
    started = time.perf_counter()
    for text in ("a" * 200_000, "a." * 100_000, "word " * 40_000):
        assert redact_reason(text).endswith("…")
    assert time.perf_counter() - started < 1


@pytest.mark.parametrize("secret", SECRETS)
def test_the_first_cut_leaves_no_half_secret(secret):
    # a long link shrinks to "[link]", which brings what follows it into the 300 characters that are kept
    for room in range(1, len(secret) + 2):
        link = "https://e.org/" + "x" * (MAX_REASON_INPUT - 15 - room)
        out = redact_reason(f"{link} {secret} and more")
        assert not re.search("hunter2|jane|bob|abcd|AKIA|AIza|a94a|eyJ|sk-|ghp", out), room
