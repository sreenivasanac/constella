"""A paid API that is out of money is asked once; one that is only busy is asked again."""

import httpx
import pytest

from constella._http import worth_retrying
from constella.core.models import Item
from constella.enrich import describe
from constella.enrich.describe import RETRIES
from constella.providers import Jev, JevError, Question
from constella.providers.jev import MAX_RETRIES

OUT_OF_MONEY = [
    {"type": "insufficient_quota", "code": "credit_balance_exhausted"},  # as OpenAI answered on 2026-12-23
    {"type": "insufficient_quota", "code": None}, {"type": "x", "code": "project_spend_limit_exceeded"}, {"type": "x", "code": "organization_spend_limit_exceeded"},
]
BUSY = [
    {"error": {"type": "tokens", "code": "rate_limit_exceeded"}}, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "quota"}},  # Gemini's rate limit
    [{"error": {}}], {"error": "slow down"}, {"detail": "x"}, None,
]


@pytest.fixture
def ask(monkeypatch):
    """Ask through both clients. Returns how many requests each one made, and the error each reported."""

    async def no_wait(seconds):
        pass

    monkeypatch.setattr("asyncio.sleep", no_wait)

    def run(reply):
        sent = []

        def handle(request):
            sent.append(request)
            return httpx.Response(429, json=reply) if reply is not None else httpx.Response(429, text="<html>")

        transport = httpx.MockTransport(handle)
        with pytest.raises(JevError) as failed:
            Jev(api_key="k", provider="openai", transport=transport).ask([(Question("noul", "Is it?"), 1, "x")])
        first = len(sent)
        described = describe([Item("a", "x")], "https://llm.example/v1", "m", (1, 1), dry_run=False, transport=transport)
        return first, len(sent) - first, str(failed.value), described.error

    return run


@pytest.mark.parametrize("error", OUT_OF_MONEY)
def test_no_retry_when_the_money_is_gone(ask, error):
    decided, described, *errors = ask({"error": error | {"message": "You have no credits remaining."}})
    assert (decided, described) == (1, 1) and all("no credits remaining" in e for e in errors)


@pytest.mark.parametrize("reply", BUSY)
def test_a_busy_service_is_asked_again(ask, reply):
    assert ask(reply)[:2] == (MAX_RETRIES + 1, RETRIES + 1)


@pytest.mark.parametrize("status, again", [(425, True), (429, True), (500, True), (502, True), (503, True), (504, True), (529, True), (400, False), (401, False), (402, False)])
def test_which_statuses_are_worth_another_try(status, again):
    assert worth_retrying(httpx.Response(status, text="no")) is again
