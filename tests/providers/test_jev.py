import json

import httpx
import pytest

from constella.core.models import NEW_CATEGORY_CHOICE_KEY, NONE_CHOICE_KEY
from constella.providers import Answer, DiskCache, Jev, JevError, Question, ask_cached, cache_key, estimate
from constella.providers.jev import CHARS_PER_TOKEN, MAX_RETRIES, NEW_CATEGORY_WIRE_NAME, NONE_WIRE_NAME, PROVIDERS

Q = Question("noul", "Is this about cats?")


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
    q2 = Question("noul", "Is this about dogs?", "It is.", "It is not.")
    answers, spend = jev.ask([(Q, 1, "a cat"), (q2, 1, "a cat"), (Q, 2, "a dog")], by="item")
    assert len(calls) == 2 and spend.requests == 2
    first = next(c for c in calls if c["state"] == "a cat")
    assert len(first["questions"]) == 2
    assert {"true": "It is.", "false": "It is not."} in [q.get("criteria") for q in first["questions"].values()]
    assert [a.value for a in answers] == [0.9, 0.9, 0.1]


def test_score_is_scaled_to_0_1():
    jev = Jev(api_key="k", transport=server([]))
    (answer,), _ = jev.ask([(Question("score", "How good?", levels=("bad", "ok", "good")), 1, "x")])
    assert answer == Answer(0.75, confidence=0.4, level_probabilities=(0.2, 0.1, 0.7))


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
                out[name] = {"type": "score", "name": name, "score": 1.5, "confidence": 0.4, "probabilities": [{"value": i, "label": "x", "probability": x} for i, x in enumerate((0.2, 0.1, 0.7))]}
        if provider == "gemini":
            return httpx.Response(200, json={"answers": out, "usage": {"total_input_tokens": 1000}})
        return httpx.Response(200, json={"answers": list(out.values()),
                                         "usage": {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 400, "cache_write_tokens": 100}}})

    return httpx.MockTransport(handle)


@pytest.mark.parametrize("provider", ["gemini", "openai"])
def test_other_providers_get_their_own_request_shape_and_price(provider):
    calls = []
    jev = Jev(api_key="k", provider=provider, transport=provider_server(calls, provider))
    q2 = Question("noul", "Is this about dogs?", "It is.", "It is not.")
    score = Question("score", "How good?", levels=("bad", "ok", "good"))
    answers, spend = jev.ask([(Q, 1, "a cat"), (q2, 1, "a cat"), (score, 1, "a cat"), (Q, 2, "a dog")], by="item")
    assert [a.value for a in answers] == [0.9, 0.9, 0.75, 0.1] and answers[2].confidence == 0.4
    assert answers[2].level_probabilities == (0.2, 0.1, 0.7)
    headers, body = calls[0]
    assert body["model"] == ("gemini-decision-2" if provider == "gemini" else "gpt-6-luna")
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
        ask_cached(jev, [(Q, 1, "a cat"), (Question("noul", "Is this about dogs?"), 1, "a cat")], cache, by="item")
    answers, spend = err.value.partial
    assert answers == [Answer(0.8), None] and spend.input_tokens == 100
    assert len(cache.get_many([cache_key(jev, Q, "a cat", "item")])) == 1  # the answered one is cached


def test_by_question_moves_noul_criteria_into_each_openai_question():
    calls = []
    jev = Jev(api_key="k", provider="openai", transport=provider_server(calls, "openai"))
    q = Question("noul", "Is this about dogs?", "It is.", "It is not.")
    jev.ask([(q, 1, "a cat"), (q, 2, "a dog")])
    body = calls[0][1]
    assert body["input"] == "Check: Is this about dogs?"
    assert all(x["instructions"].endswith("Yes means: It is.\nNo means: It is not.") for x in body["questions"])


def test_estimate_counts_criteria_copied_into_each_question():
    q = Question("noul", "Is this about dogs?", "y" * 1000, "n" * 1000)
    pairs = [(q, n, "x") for n in range(100)]
    assert estimate(pairs, provider="gemini").input_tokens > 100 * 500  # copied 100 times, not once
    assert estimate(pairs).input_tokens < 10_000  # TypeSafe sends them once, in the state


def test_no_request_holds_more_than_400_questions():
    qs = [Question("noul", f"Is this about topic {n}?") for n in range(401)]
    assert estimate([(q, 1, "x") for q in qs], by="item").requests == 2


def test_fastino_sends_the_system_one_shape_and_reads_its_weighted_score():
    calls = []

    def handle(request):
        body = json.loads(request.content)
        calls.append((dict(request.headers), body))
        ans = {k: {"type": "score", "score": 2, "expected_level": 1.5, "confidence": 0.4, "probabilities": {"0": 0.1, "1": 0.3, "2": 0.6}}
               if q["type"] == "score" else {"type": "noul", "noul": 0.9} for k, q in body["questions"].items()}
        return httpx.Response(200, json={"model": "glide", "answers": ans, "usage": {"input_tokens": 1000, "output_tokens": 0}})

    jev = Jev(api_key="k", provider="fastino", transport=httpx.MockTransport(handle))
    score = Question("score", "How good?", levels=("bad", "ok", "good"))
    answers, spend = jev.ask([(Q, 1, "a cat"), (score, 1, "a cat")], by="item")
    assert answers == [Answer(0.9), Answer(0.75, confidence=0.4, level_probabilities=(0.1, 0.3, 0.6))]  # expected_level 1.5 of 2, not the winning index 2
    headers, body = calls[0]
    assert headers["authorization"] == "Bearer k" and body["model"] == "fastino/GLiDE" and body["state"] == "a cat"
    assert spend.usd == pytest.approx(1000 * 0.04 / 1e6)
    assert estimate([(Q, n, "x") for n in range(10)], provider="fastino").requests == 1


def test_no_wait_after_the_last_attempt(monkeypatch):
    waits = []

    async def sleep(seconds):
        waits.append(seconds)

    monkeypatch.setattr("constella.providers.jev.asyncio.sleep", sleep)
    jev = Jev(api_key="k", transport=httpx.MockTransport(lambda r: httpx.Response(429, headers={"retry-after": "10"})))
    with pytest.raises(JevError, match="429"):
        jev.ask([(Q, 1, "a cat")])
    assert waits == [10.0] * MAX_RETRIES


def test_the_abstention_keeps_its_name_beside_a_category_called_the_same():
    options = {"c1": "Not filed yet.", "c2": "Missing topic.", NEW_CATEGORY_CHOICE_KEY: "New topic.", NONE_CHOICE_KEY: "None fits."}
    names = Question("choice", "Which?", options=options, option_names={"c1": NONE_WIRE_NAME, "c2": "Needs_New_Category"}).wire_names()
    assert names == {
        "c1": f"{NONE_WIRE_NAME} (2)",
        "c2": "Needs_New_Category (2)",
        NEW_CATEGORY_CHOICE_KEY: NEW_CATEGORY_WIRE_NAME,
        NONE_CHOICE_KEY: NONE_WIRE_NAME,
    }
    clash = Question("choice", "Which?", options={NEW_CATEGORY_CHOICE_KEY: "New", NONE_CHOICE_KEY: "None"},
                     option_names={NEW_CATEGORY_CHOICE_KEY: NONE_WIRE_NAME}).wire_names()
    assert clash == {NEW_CATEGORY_CHOICE_KEY: f"{NONE_WIRE_NAME} (2)", NONE_CHOICE_KEY: NONE_WIRE_NAME}


@pytest.mark.parametrize("by", ["item", "question"])
def test_criteria_count_towards_the_size_of_a_request(by):
    long = [Question("noul", f"Is it {n}?", "y" * 4000, "n" * 4000) for n in range(100 if by == "item" else 1)]
    pairs = [(q, 1, "x") for q in long] if by == "item" else [(long[0], n, "x") for n in range(100)]
    calls = []
    jev = Jev(api_key="k", provider="gemini", transport=provider_server(calls, "gemini"))
    jev.ask(pairs, by=by)
    assert sum(len(body["questions"]) for _, body in calls) == 100
    assert all(len(json.dumps(body)) / CHARS_PER_TOKEN <= PROVIDERS["gemini"].max_tokens for _, body in calls)


def test_a_usage_field_that_is_null_does_not_lose_the_answer():
    def reply(request):
        return httpx.Response(200, json={"answers": {"q0": {"type": "noul", "noul": 0.9}}, "usage": {"input_tokens": None, "input_tokens_details": {"cached_tokens": None}}})

    assert Jev(api_key="k", transport=httpx.MockTransport(reply)).ask([(Q, 1, "a cat")])[0][0].value == 0.9


def test_two_options_never_differ_only_in_case():
    options = {"u": "Not filed yet.", "a": "x", "b": "y", NONE_CHOICE_KEY: "None fits."}
    names = Question("choice", "Which?", options=options, option_names={"u": "Uncategorized", "a": "AI/Rag", "b": "AI/RAG"}).wire_names()
    assert names == {"u": "Uncategorized (2)", "a": "AI/Rag", "b": "AI/RAG (2)", NONE_CHOICE_KEY: NONE_WIRE_NAME}


def test_the_levels_of_a_score_are_counted_once():
    q = Question("score", "How good?", levels=("x" * 4000, "y" * 4000, "z" * 4000))
    room = PROVIDERS["typesafe"].max_tokens / (12_000 / CHARS_PER_TOKEN)  # items that fit if only the levels counted
    assert estimate([(q, n, "x") for n in range(100)]).requests <= 100 / room + 2


@pytest.mark.parametrize("provider, requests", [("typesafe", 1), ("fastino", 1), ("local", 1), ("gemini", 2), ("openai", 5)])
def test_criteria_count_per_item_only_where_they_are_sent_per_item(provider, requests):
    q = Question("noul", "Is it?", "y" * 4000, "n" * 4000)
    assert estimate([(q, n, "x") for n in range(100)], provider=provider).requests == requests
