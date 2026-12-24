"""A pretend decision API behind the real client: the test says what each question's answer is."""

import json

import httpx

from constella.providers import Jev


def fake(provider, answer, calls=None, **kw):
    """A client whose server calls ``answer(question name, question body, shared text)`` for each question."""
    calls = [] if calls is None else calls

    def handle(request):
        body = json.loads(request.content)
        calls.append(body)
        shared = body.get("state", body.get("input"))
        questions = body["questions"]
        if isinstance(questions, list):
            answers = [{"name": q["name"], **answer(q["name"], q, shared)} for q in questions]
            return httpx.Response(200, json={"answers": answers, "usage": {"input_tokens": 100}})
        answers = {k: a for k, q in questions.items() if (a := answer(k, q, shared)) is not None}
        return httpx.Response(200, json={"answers": answers, "usage": {"input_tokens": 100, "total_input_tokens": 100}})

    return Jev(api_key="k", provider=provider, transport=httpx.MockTransport(handle), **kw)
