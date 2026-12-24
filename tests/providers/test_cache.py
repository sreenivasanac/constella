import asyncio
import sqlite3

import httpx
import pytest
from hypothesis import given
from hypothesis import strategies as st

from constella.providers import (
    Answer,
    BudgetExceeded,
    DiskCache,
    Jev,
    JevError,
    Question,
    ask_cached,
    ask_cached_async,
    cache_key,
    estimate_uncached,
    estimate_uncached_async,
)

from .fakes import fake

Q = Question("noul", "Is this about cats?")
YES = lambda *_: {"type": "noul", "noul": 0.9}  # noqa: E731


class AsyncHost(dict):
    """A host's own cache, async, that notices when it is used from another loop than its own."""

    loop = None

    async def get_many(self, keys):
        assert self.loop in (None, asyncio.get_running_loop())
        return {k: self[k] for k in keys if k in self}

    async def put_many(self, entries):
        self.update({k: e[3] for k, e in entries.items()})


class SyncHost(dict):
    def get_many(self, keys):
        return {k: self[k] for k in keys if k in self}

    def put_many(self, entries):
        self.update({k: e[3] for k, e in entries.items()})


def test_only_what_is_missing_is_asked(tmp_path):
    calls = []
    client, cache = fake("typesafe", YES, calls), DiskCache(tmp_path / "c.sqlite")
    pairs = [(Q, "1", "a"), (Q, "2", "b"), (Q, "3", "a")]  # items 1 and 3 have the same text
    answers, spend = ask_cached(client, pairs, cache)
    assert len(calls[0]["questions"]) == 2 and len(answers) == 3 and (spend.asked, spend.cached) == (2, 1)
    answers, spend = ask_cached(client, [*pairs, (Q, "4", "c")], DiskCache(tmp_path / "c.sqlite"))  # reopened from disk
    assert len(calls[1]["questions"]) == 1 and spend.cached == 3 and answers[0] == Answer(0.9)
    assert ask_cached(client, pairs, None)[1].cached == 1 and len(calls) == 3


def test_what_changes_the_key():
    a, b = fake("typesafe", YES), fake("fastino", YES)
    base = cache_key(a, Q, "text", "item")
    choice = lambda **kw: Question("choice", "Which?", **{"options": {"x": "X.", "y": "Y."}, **kw})  # noqa: E731
    changed = [
        cache_key(b, Q, "text", "item"),
        cache_key(fake("typesafe", YES, model="jev-2"), Q, "text", "item"),
        cache_key(Jev(api_key="k", url="https://elsewhere.example/v1"), Q, "text", "item"),
        cache_key(a, Q, "text", "question"),  # the two layouts give different probabilities
        cache_key(a, Q, "text!", "item"),
        cache_key(a, Question("noul", "Is this about cats!"), "text", "item"),
        cache_key(a, Question("noul", Q.instructions, "yes", "no"), "text", "item"),
        cache_key(a, choice(), "text", "item"),
        cache_key(a, choice(options={"x": "X!", "y": "Y."}), "text", "item"),
        cache_key(a, choice(option_names={"x": "Ex"}), "text", "item"),
        # the same words sent, but the answer names other ids
        cache_key(a, choice(options={"p": "X.", "q": "Y."}, option_names={"p": "x", "q": "y"}), "text", "item"),
    ]
    assert len({base, *changed}) == len(changed) + 1
    assert cache_key(fake("typesafe", YES), Question("noul", "Is this about cats?"), "text", "item") == base


ANSWERS = st.builds(Answer, st.none() | st.floats(0, 1), st.none() | st.text(max_size=5), st.none() | st.floats(0, 1),
                    option_probabilities=st.none() | st.dictionaries(st.text(max_size=5), st.floats(0, 1), min_size=1, max_size=4)) \
    | st.builds(Answer, st.floats(0, 1), level_probabilities=st.lists(st.floats(0, 1), min_size=2, max_size=5).map(tuple))


@given(st.dictionaries(st.text(min_size=1, max_size=8), ANSWERS, max_size=5))
def test_disk_gives_back_what_it_was_given(entries):
    cache = DiskCache(":memory:")
    cache.put_many({k: ("p", "m", "item", a) for k, a in entries.items()})
    assert cache.get_many([*entries, "missing" * 3]) == entries


def test_reads_are_batched(tmp_path):
    cache = DiskCache(tmp_path / "c.sqlite")
    cache.put_many({f"k{n}": ("p", "m", "item", Answer(0.5)) for n in range(5000)})
    statements = []
    cache._db.set_trace_callback(statements.append)
    assert len(cache.get_many([f"k{n}" for n in range(5000)])) == 5000
    assert len(statements) == 10


def test_an_old_cache_file_is_left_alone(tmp_path):
    db = sqlite3.connect(tmp_path / "c.sqlite")
    db.execute("CREATE TABLE answers (q TEXT, value REAL)")
    db.execute("INSERT INTO answers VALUES ('q', 0.5)")
    db.commit()
    DiskCache(tmp_path / "c.sqlite").put_many({"k": ("p", "m", "item", Answer(0.1))})
    assert db.execute("SELECT * FROM answers").fetchall() == [("q", 0.5)]


def test_disk_cache_from_many_threads_at_once(tmp_path):
    cache = DiskCache(tmp_path / "c.sqlite")
    client = fake("typesafe", YES)

    async def go():
        runs = [ask_cached_async(client, [(Q, str(n), f"text {n} {r}") for n in range(20)], cache, "item") for r in range(8)]
        return await asyncio.gather(*runs)

    assert all(len(answers) == 20 for answers, _ in asyncio.run(go()))
    assert ask_cached(client, [(Q, "0", "text 0 7")], cache, "item")[1].asked == 0


@pytest.mark.parametrize("host", [SyncHost, AsyncHost])
def test_a_host_brings_any_cache_with_two_methods(host):
    calls, cache = [], host()
    client = fake("typesafe", YES, calls)
    for _ in range(2):
        ask_cached(client, [(Q, "1", "a")], cache)
    assert len(calls) == 1 and len(cache) == 1


def test_inside_a_running_loop():
    client = fake("typesafe", YES)

    async def go():
        cache = AsyncHost()
        cache.loop = asyncio.get_running_loop()
        with pytest.raises(RuntimeError, match="ask_cached_async"):
            ask_cached(client, [(Q, "1", "a")], cache)
        with pytest.raises(RuntimeError, match="estimate_uncached_async"):
            estimate_uncached(client, [(Q, "1", "a")], cache)
        await ask_cached_async(client, [(Q, "1", "a")], cache)
        assert (await estimate_uncached_async(client, [(Q, "1", "a")], cache)).asked == 0
        return ask_cached(client, [(Q, "1", "a")], SyncHost())[1].asked  # a plain cache is fine

    assert asyncio.run(go()) == 1


def test_estimate_counts_only_what_is_missing_and_the_limit_stops_the_call():
    calls = []
    client, cache = fake("typesafe", YES, calls), SyncHost()
    pairs = [(Q, str(n), f"text {n}") for n in range(10)]
    ask_cached(client, pairs[:5], cache, "item")
    half, full = estimate_uncached(client, pairs, cache, "item"), estimate_uncached(client, pairs, None, "item")
    assert (half.asked, half.cached, full.asked) == (5, 5, 10) and half.usd == pytest.approx(full.usd / 2)
    calls.clear()
    with pytest.raises(BudgetExceeded, match="nothing was sent") as err:
        ask_cached(client, pairs, cache, "item", max_usd=half.usd * 0.9)
    assert calls == [] and err.value.estimate.asked == 5
    ask_cached(client, pairs, cache, "item", max_usd=half.usd)
    ask_cached(client, pairs, cache, "item", max_usd=0)  # everything is held, so nothing is spent
    assert len(calls) == 5


def test_a_failed_request_does_not_lose_the_others():
    cache = SyncHost()

    def handle(request):
        if b"boom" in request.content:
            return httpx.Response(400, text="no")
        return httpx.Response(200, json={"answers": {"q0": {"type": "noul", "noul": 0.7}}, "usage": {"input_tokens": 5}})

    client = Jev(api_key="k", transport=httpx.MockTransport(handle))
    with pytest.raises(JevError, match="400") as err:
        ask_cached(client, [(Q, "0", "held"), (Q, "1", "boom"), (Q, "2", "b")], cache, "item")
    assert err.value.partial[0] == [Answer(0.7), None, Answer(0.7)] and err.value.partial[1].input_tokens == 10
    assert len(cache) == 2


def test_answers_are_stored_while_the_rest_is_still_running():
    cache, first_stored = SyncHost(), []

    async def handle(request):
        if b"slow" in request.content:
            while not cache:
                await asyncio.sleep(0.001)
            first_stored.append(len(cache))
            raise asyncio.CancelledError  # the run is stopped here
        return httpx.Response(200, json={"answers": {"q0": {"type": "noul", "noul": 0.7}}})

    client = Jev(api_key="k", transport=httpx.MockTransport(handle))

    async def go():
        await asyncio.wait_for(ask_cached_async(client, [(Q, "1", "fast"), (Q, "2", "slow")], cache, "item"), 5)

    with pytest.raises((asyncio.CancelledError, JevError)):
        asyncio.run(go())
    assert first_stored == [1] and len(cache) == 1


def test_a_partial_failure_lines_up_with_what_was_asked(tmp_path):
    """Cached, repeated and failed questions in one call: each answer stays with its own item."""
    cache = DiskCache(tmp_path / "a.sqlite")
    ask_cached(fake("typesafe", lambda *_: {"probability": 0.9}), [(Q, "held", "held text")], cache, "item")
    client = fake("typesafe", lambda name, q, shared: None if "bad" in str(shared) else {"probability": 0.2})
    pairs = [(Q, "new", "new text"), (Q, "held", "held text"), (Q, "bad", "bad text"), (Q, "twin", "new text")]
    with pytest.raises(JevError) as err:
        ask_cached(client, pairs, cache, "item")
    answers, spend = err.value.partial
    assert [a and a.value for a in answers] == [0.2, 0.9, None, 0.2] and spend.cached == 2
