import json

import httpx
import pytest

import constella.jev as jev_module
from constella.jev import Answer, DiskCache, Jev, JevError, Question, Spend, ask_cached, cache_key, estimate

Q = Question("Is this about cats?")


def server(calls, fail_first=0, status=429):
    """A fake Jev endpoint: says yes (0.9) when the text mentions a cat."""

    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        if len(calls) <= fail_first:
            return httpx.Response(status, headers={"retry-after": "0"}, text="slow down")
        answers = {}
        for qid, q in body["questions"].items():
            text = json.dumps([body["state"], q["instructions"]])
            if q["type"] == "noul":
                answers[qid] = {"type": "noul", "noul": 0.9 if "cat" in text.replace("cats?", "") else 0.1}
            else:
                answers[qid] = {"type": "score", "score": 1.5, "confidence": 0.4, "probabilities": {"0": 0.2, "1": 0.1, "2": 0.7}}
        return httpx.Response(200, json={"model": body["model"], "answers": answers, "usage": {"input_tokens": 1000, "output_tokens": 1}})

    return httpx.MockTransport(handle)


def test_packs_many_items_into_one_request_per_question():
    calls = []
    jev = Jev(api_key="k", transport=server(calls))
    pairs = [(Q, n, "a cat" if n % 2 else "a dog") for n in range(250)]
    answers, spend = jev.ask(pairs)
    assert [a.value for a in answers[:4]] == [0.1, 0.9, 0.1, 0.9]
    assert len(calls) == 3 and sorted(len(c["questions"]) for c in calls) == [50, 100, 100]
    assert calls[0]["state"] == Q.instructions and calls[0]["model"] == "jev-1.14.0"
    assert spend.requests == 3 and spend.asked == 250 and spend.input_tokens == 3000
    assert spend.usd == pytest.approx(3000 * 0.042 / 1e6)


def test_by_item_sends_the_text_once_with_all_its_questions():
    calls = []
    jev = Jev(api_key="k", transport=server(calls))
    q2 = Question("Is this about dogs?", "It is.", "It is not.")
    answers, spend = jev.ask([(Q, 1, "a cat"), (q2, 1, "a cat"), (Q, 2, "a dog")], by="item")
    assert len(calls) == 2 and spend.requests == 2
    first = next(c for c in calls if c["state"] == "a cat")
    assert len(first["questions"]) == 2
    assert {"true": "It is.", "false": "It is not."} in [q.get("criteria") for q in first["questions"].values()]
    assert [a.value for a in answers] == [0.9, 0.9, 0.1]


def test_score_is_scaled_to_0_1():
    jev = Jev(api_key="k", transport=server([]))
    (answer,), _ = jev.ask([(Question("How good?", levels=("bad", "ok", "good")), 1, "x")])
    assert answer == Answer(0.75, 0.4)


def test_retries_rate_limits_then_succeeds(monkeypatch):
    calls = []
    jev = Jev(api_key="k", transport=server(calls, fail_first=2))
    answers, spend = jev.ask([(Q, 1, "a cat")])
    assert len(calls) == 3 and answers[0].value == 0.9 and spend.requests == 1


def test_bad_request_is_not_retried():
    calls = []
    jev = Jev(api_key="k", transport=server(calls, fail_first=99, status=422))
    with pytest.raises(JevError, match="422"):
        jev.ask([(Q, 1, "a cat")])
    assert len(calls) == 1


def test_missing_key(monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    with pytest.raises(JevError):
        Jev()


def test_estimate_counts_one_overhead_per_request():
    one = estimate([(Q, 1, "x" * 400)])
    hundred = estimate([(Q, n, "x" * 400) for n in range(100)])
    assert one.requests == hundred.requests == 1
    assert hundred.input_tokens < 100 * one.input_tokens / 2  # packing is what saves money
    assert estimate([(Q, n, "x") for n in range(100)], by="item").requests == 100


class FakeJev:
    model = "fake"

    def __init__(self):
        self.asked = []

    def ask(self, pairs, by="question"):
        self.asked.append(list(pairs))
        return [Answer(0.9)] * len(pairs), Spend(requests=1, asked=len(pairs), input_tokens=10, usd=0.01)


def test_cache_asks_only_what_is_missing(tmp_path):
    cache, jev = DiskCache(tmp_path / "c.sqlite"), FakeJev()
    pairs = [(Q, 1, "a"), (Q, 2, "b"), (Q, 1, "a")]  # one duplicate
    answers, spend = ask_cached(jev, pairs, cache)
    assert len(jev.asked[0]) == 2 and len(answers) == 3 and spend.cached == 1

    answers, spend = ask_cached(jev, pairs + [(Q, 3, "c")], DiskCache(tmp_path / "c.sqlite"))  # reopened from disk
    assert [p[1] for p in jev.asked[1]] == [3] and spend.cached == 3 and answers[0] == Answer(0.9)


def test_cache_key_changes_with_question_text_and_model():
    base = cache_key(Q, 1, "a", "m")
    assert cache_key(Question("Is this about dogs?"), 1, "a", "m") != base  # reworded question
    assert cache_key(Q, 1, "a changed", "m") != base  # changed item text
    assert cache_key(Q, 1, "a", "m2") != base  # another model
    assert cache_key(Question("Is this about cats?", "yes", "no"), 1, "a", "m") != base  # criteria added


def test_host_cache_needs_only_two_methods():
    class Host(dict):
        def get_many(self, keys):
            return {k: self[k] for k in keys if k in self}

        put_many = dict.update

    host, jev = Host(), FakeJev()
    ask_cached(jev, [(Q, 1, "a")], host)
    ask_cached(jev, [(Q, 1, "a")], host)
    assert len(jev.asked) == 1 and len(host) == 1


def test_partial_answers_survive_a_failed_request(tmp_path):
    class Half(FakeJev):
        def ask(self, pairs, by="question"):
            err = JevError("boom")
            err.partial = ([Answer(0.7), None], Spend())
            raise err

    cache = DiskCache(tmp_path / "c.sqlite")
    with pytest.raises(JevError):
        ask_cached(Half(), [(Q, 1, "a"), (Q, 2, "b")], cache)
    assert list(cache.get_many([cache_key(Q, 1, "a", "fake"), cache_key(Q, 2, "b", "fake")]).values()) == [Answer(0.7)]


def provider_server(calls, provider):
    """A fake Gemini or OpenAI decision endpoint answering in that provider's own shape."""

    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append((dict(request.headers), body))
        qs = body["questions"].items() if provider == "gemini" else [(q["name"], q) for q in body["questions"]]
        out = {}
        for name, q in qs:
            yes = 0.9 if "cat" in (body["input"] + json.dumps(q["instructions"])).replace("cats?", "") else 0.1
            if q["type"] in ("noul", "predicate"):
                out[name] = {"type": q["type"], "noul": yes} if provider == "gemini" else {"type": "predicate", "name": name, "probability": yes}
            elif provider == "gemini":
                out[name] = {"type": "score", "score": 1.5, "confidence": 0.4, "probabilities": {"0": 0.2, "1": 0.1, "2": 0.7}}
            else:
                out[name] = {"type": "score", "name": name, "score": 1.5, "confidence": 0.4, "probabilities": [{"value": i} for i in range(3)]}
        if provider == "gemini":
            return httpx.Response(200, json={"answers": out, "usage": {"total_input_tokens": 1000}})
        return httpx.Response(200, json={"answers": list(out.values()),
                                         "usage": {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 400, "cache_write_tokens": 100}}})

    return httpx.MockTransport(handle)


@pytest.mark.parametrize("provider", ["gemini", "openai"])
def test_other_providers_get_their_own_request_shape_and_price(provider):
    calls = []
    jev = Jev(api_key="k", provider=provider, transport=provider_server(calls, provider))
    q2 = Question("Is this about dogs?", "It is.", "It is not.")
    score = Question("How good?", levels=("bad", "ok", "good"))
    answers, spend = jev.ask([(Q, 1, "a cat"), (q2, 1, "a cat"), (score, 1, "a cat"), (Q, 2, "a dog")], by="item")
    assert [a.value for a in answers] == [0.9, 0.9, 0.75, 0.1] and answers[2].confidence == 0.4
    headers, body = calls[0]
    assert body["model"] == ("gemini-decision-1" if provider == "gemini" else "gpt-6-luna")
    if provider == "gemini":
        assert headers["x-goog-api-key"] == "k"
        assert {"true_description": "It is.", "false_description": "It is not."} in [q.get("criteria") for q in body["questions"].values()]
        assert spend.usd == pytest.approx(2000 * 0.10 / 1e6)
    else:
        assert headers["authorization"] == "Bearer k"
        assert any("Yes means: It is." in q["instructions"] for q in body["questions"])
        assert spend.usd == pytest.approx(2 * (500 * 0.10 + 400 * 0.01 + 100 * 0.125) / 1e6)  # reads cheaper, writes dearer


def test_by_question_sends_plain_text_to_other_providers():
    calls = []
    jev = Jev(api_key="k", provider="gemini", transport=provider_server(calls, "gemini"))
    answers, _ = jev.ask([(Q, n, "a cat" if n else "a dog") for n in range(3)])
    assert [a.value for a in answers] == [0.1, 0.9, 0.9]
    assert all(isinstance(q["instructions"], str) for q in calls[0][1]["questions"].values())


def test_unknown_provider_and_missing_key(monkeypatch):
    with pytest.raises(JevError, match="unknown provider"):
        Jev(api_key="k", provider="nope")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(JevError, match="GEMINI_API_KEY"):
        Jev(provider="gemini")


def test_estimate_uses_the_provider_price_and_overheads():
    pairs = [(Q, n, "x" * 400) for n in range(100)]
    jev_cost, gem, oai = (estimate(pairs, provider=p) for p in ("typesafe", "gemini", "openai"))
    assert jev_cost.input_tokens < gem.input_tokens < oai.input_tokens
    assert gem.usd == pytest.approx(gem.input_tokens * 0.10 / 1e6)


def test_a_refusal_keeps_the_other_paid_answers(tmp_path):
    def handle(request):
        qs = json.loads(request.content)["questions"]
        ans = [{"type": "refusal", "name": q["name"]} if "dogs" in q["instructions"] else
               {"type": "predicate", "name": q["name"], "probability": 0.8} for q in qs]
        return httpx.Response(200, json={"answers": ans, "usage": {"input_tokens": 100}})

    jev = Jev(api_key="k", provider="openai", transport=httpx.MockTransport(handle))
    cache = DiskCache(tmp_path / "c.sqlite")
    with pytest.raises(JevError, match="refused 1 of 2") as err:
        ask_cached(jev, [(Q, 1, "a cat"), (Question("Is this about dogs?"), 1, "a cat")], cache, by="item")
    answers, spend = err.value.partial
    assert answers == [Answer(0.8), None] and spend.input_tokens == 100
    assert len(cache.get_many([cache_key(Q, 1, "a cat", "gpt-6-luna")])) == 1  # the answered one is cached


def test_by_question_moves_noul_criteria_into_each_openai_question():
    calls = []
    jev = Jev(api_key="k", provider="openai", transport=provider_server(calls, "openai"))
    q = Question("Is this about dogs?", "It is.", "It is not.")
    jev.ask([(q, 1, "a cat"), (q, 2, "a dog")])
    body = calls[0][1]
    assert body["input"] == "Check: Is this about dogs?"
    assert all(x["instructions"].endswith("Yes means: It is.\nNo means: It is not.") for x in body["questions"])


def test_estimate_counts_criteria_copied_into_each_question():
    q = Question("Is this about dogs?", "y" * 1000, "n" * 1000)
    pairs = [(q, n, "x") for n in range(100)]
    assert estimate(pairs, provider="gemini").input_tokens > 100 * 500  # copied 100 times, not once
    assert estimate(pairs).input_tokens < 10_000  # TypeSafe sends them once, in the state


def test_no_request_holds_more_than_400_questions():
    qs = [Question(f"Is this about topic {n}?") for n in range(401)]
    assert estimate([(q, 1, "x") for q in qs], by="item").requests == 2


def test_fastino_sends_the_system_one_shape_and_reads_its_weighted_score():
    calls = []

    def handle(request):
        body = json.loads(request.content); calls.append((dict(request.headers), body))
        ans = {k: {"type": "score", "score": 2, "expected_level": 1.5, "confidence": 0.4, "probabilities": {"0": 0.1, "1": 0.3, "2": 0.6}}
               if q["type"] == "score" else {"type": "noul", "noul": 0.9} for k, q in body["questions"].items()}
        return httpx.Response(200, json={"model": "glide", "answers": ans, "usage": {"input_tokens": 1000, "output_tokens": 0}})

    jev = Jev(api_key="k", provider="fastino", transport=httpx.MockTransport(handle))
    score = Question("How good?", levels=("bad", "ok", "good"))
    answers, spend = jev.ask([(Q, 1, "a cat"), (score, 1, "a cat")], by="item")
    assert answers == [Answer(0.9), Answer(0.75, 0.4)]  # expected_level 1.5 of 2, not the winning index 2
    headers, body = calls[0]
    assert headers["authorization"] == "Bearer k" and body["model"] == "fastino/GLiDE" and body["state"] == "a cat"
    assert spend.usd == pytest.approx(1000 * 0.04 / 1e6)
    assert estimate([(Q, n, "x") for n in range(10)], provider="fastino").requests == 1
