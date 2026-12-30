"""What goes on the wire and how it is read back, per provider. Shapes come from each provider's documentation."""

import asyncio
import json
from pathlib import Path

import pytest

from constella.core.models import NONE_CHOICE_DESC, NONE_CHOICE_KEY
from constella.providers import PROVIDERS, Answer, Jev, JevError, Question, estimate
from constella.providers.jev import _plan, _request

from .fakes import fake

GOLDEN = json.loads((Path(__file__).parent / "golden" / "v0_2_0_requests.json").read_text())
CLOUD = ["typesafe", "fastino", "gemini", "openai"]


@pytest.mark.parametrize("case", GOLDEN)
def test_yes_no_and_score_requests_are_what_v0_2_0_sent(case):
    """The 0.80 cut-off was measured with this wording, so it may not drift. Only Gemini's model name changed."""
    provider, by = case.split("/")
    questions = [Question("noul", "Is this about cats?"), Question("noul", "Is this about dogs?", "It is.", "It is not."), Question("score", "How good?", levels=("bad", "ok", "good"))]
    pairs = [(q, i, t) for q in questions for i, t in (("1", "a cat — naps"), ("2", "a dog"))]
    sent = [_request(provider, PROVIDERS[provider].model, state, qs) for state, qs, _ in _plan(pairs, by, PROVIDERS[provider])]
    old = GOLDEN[case]["bodies"]
    for body in old:
        body["model"] = body["model"].replace("gemini-decision-1", "gemini-decision-2")
    assert json.dumps(sent) == json.dumps(old)
    est = estimate(pairs, by, provider).input_tokens
    if provider in ("typesafe", "fastino"):
        assert est == GOLDEN[case]["estimate_tokens"]
    else:
        # estimate() now measures exact rendered provider wire bytes (true_description / OpenAI predicate prefix)
        assert est >= GOLDEN[case]["estimate_tokens"]


TEAM = Question("choice", "Which team?", options={"id-1": "Payments.", "id-2": "Delivery.", NONE_CHOICE_KEY: NONE_CHOICE_DESC}, option_names={"id-1": "Shop/Billing", "id-2": "Shop/Shipping"})
WIRE = {"Shop/Billing": "Payments.", "Shop/Shipping": "Delivery.", "uncategorized": NONE_CHOICE_DESC}


@pytest.mark.parametrize("provider", CLOUD)
def test_choice_sends_readable_names_and_answers_with_ids(provider):
    calls = []

    def answer(name, q, shared):
        p = {"Shop/Billing": 0.7, "Shop/Shipping": 0.1, "uncategorized": 0.2}
        if provider == "openai":
            p = [{"value": k, "probability": v} for k, v in p.items()]
        return {"type": "choice", "choice": "Shop/Billing", "confidence": 0.6, "probabilities": p}

    (got,), _ = fake(provider, answer, calls).ask([(TEAM, "1", "charged twice")], by="item")
    assert got == Answer(0.7, "id-1", 0.6, {"id-1": 0.7, "id-2": 0.1, NONE_CHOICE_KEY: 0.2})
    body = calls[0]
    if provider == "openai":
        assert body["questions"] == [{"type": "choice", "name": "q0", "instructions": "Which team?", "choices": [{"value": k, "description": v} for k, v in WIRE.items()]}]
    else:
        assert body["questions"] == {"q0": {"type": "choice", "instructions": "Which team?", "criteria": WIRE}}
    assert body["input" if provider in ("openai", "gemini") else "state"] == "charged twice"
    assert "id-1" not in json.dumps(body) and "__none__" not in json.dumps(body)


def test_abstaining_and_missing_probabilities():
    (got,), _ = fake("gemini", lambda *_: {"type": "choice", "choice": "uncategorized"}).ask([(TEAM, "1", "x")], by="item")
    assert got == Answer(None, NONE_CHOICE_KEY, None, None)


@pytest.mark.parametrize("bad", [
    {"type": "choice", "choice": "Shop/Returns", "confidence": 1.0, "probabilities": {"Shop/Returns": 1.0}},  # never offered
    {"type": "choice", "choice": "Shop/Billing", "probabilities": {"Shop/Billing": 0.5, "Other": 0.5}},
    {"type": "choice", "choice": "Shop/Billing", "probabilities": {"Shop/Billing": 7}},
    {"type": "choice"},
    None,  # left out of the reply
])
def test_an_unusable_answer_is_refused_and_the_rest_is_kept(bad):
    client = fake("gemini", lambda name, q, _: bad if q["type"] == "choice" else {"type": "noul", "noul": 0.9, "confidence": 0.9})
    with pytest.raises(JevError, match="refused 1 of 2") as err:
        client.ask([(TEAM, "1", "x"), (Question("noul", "Is it?"), "1", "x")], by="item")
    answers, spend = err.value.partial
    assert answers == [None, Answer(0.9, confidence=0.9)] and spend.input_tokens == 100


def test_names_that_clash_or_run_long_stay_unique():
    long = "Top/" + "x" * 200
    q = Question("choice", "?", options=dict.fromkeys(["a", "b", "c", "d", NONE_CHOICE_KEY], "d"),
                 option_names={"a": long + "/Leaf", "b": "Other" + long + "/Leaf", "c": "uncategorized", "d": "D"})
    names = q.wire_names()
    assert len(set(names.values())) == 5 and all(len(n) <= 128 for n in names.values())
    assert names["a"].endswith("/Leaf") and names["d"] == "D" and (names["c"], names[NONE_CHOICE_KEY]) == ("uncategorized (2)", "uncategorized")
    assert q.wire_names() == names


def test_a_choice_is_asked_per_item():
    with pytest.raises(ValueError, match='by="item"'):
        fake("gemini", None).ask([(TEAM, "1", "x")], by="question")


@pytest.mark.parametrize("kwargs", [
    dict(kind="choice", instructions="?"), dict(kind="choice", instructions="?", options={"a": "x"}), dict(kind="score", instructions="?", levels=("one",)),
    dict(kind="noul", instructions="?", levels=("a", "b")), dict(kind="choice", instructions="?", options={str(n): "x" for n in range(256)}), dict(kind="maybe", instructions="?"),
])
def test_malformed_questions_are_refused(kwargs):
    with pytest.raises(ValueError):
        Question(**kwargs)


def test_each_provider_packs_to_its_own_limit():
    questions = [(Question("noul", f"Is it {n}?"), "1", "x") for n in range(1001)]
    assert estimate(questions, "item", "gemini").requests == 2
    assert estimate(questions, "item", "openai").requests == 3
    # the shared text counts: 100,000 characters leave room for about 580 of these questions under 48,000 tokens
    assert estimate([(q, i, "x" * 100_000) for q, i, _ in questions[:400]], "item", "typesafe").requests == 1
    assert estimate([(q, i, "x" * 170_000) for q, i, _ in questions[:400]], "item", "typesafe").requests == 4


def test_local_server_needs_no_key(monkeypatch):
    for p in PROVIDERS.values():
        monkeypatch.delenv(p.key_env, raising=False)
    local = Jev(provider="local")
    assert local.is_local and local.concurrency == 1 and estimate([(TEAM, "1", "x")], "item", "local").usd == 0
    assert Jev(api_key="k", url="http://localhost:9/v1").is_local
    assert not Jev(api_key="k").is_local and not Jev(api_key="k", url="https://localhost.example.com/").is_local


def test_ask_works_inside_a_running_loop():
    client = fake("gemini", lambda *_: {"type": "noul", "noul": 0.9})
    pairs = [(Question("noul", "Is it?"), "1", "x")]

    async def server():
        return client.ask(pairs)[0][0].value, (await client.ask_async(pairs))[0][0].value

    assert asyncio.run(server()) == (0.9, 0.9)

    async def failing():
        fake("gemini", lambda *_: None).ask(pairs)

    with pytest.raises(JevError, match="refused"):  # the error crosses the thread too
        asyncio.run(failing())
