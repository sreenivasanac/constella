"""A client for decision APIs: yes/no questions ("noul"), one-of-many choices and scores on a scale.

Providers: TypeSafe Jev (the default), Fastino GLiDE, Google's Gemini Decisions API, OpenAI's Decisions API,
and a local server that speaks TypeSafe's format. Pick one with ``Jev(provider=...)``.

One call takes many (question, item id, text) triples and packs them into as few requests as possible, because
every request carries a fixed token overhead. Numbers in the constants below were measured on 2026-11-21 and
2026-12-05, see ``agentic_development_docs/measurements_2026-11-21_jev.md``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import httpx

from constella._http import worth_retrying
from constella._local import is_loopback_url
from constella._sync import run as _run
from constella.core.models import MAX_CHOICE_OPTIONS, NEW_CATEGORY_CHOICE_KEY, NONE_CHOICE_KEY
from constella.providers.cache import Answer, ScoreCache, call, is_async

JEV_URL = "https://api.typesafe.ai/v1/systemone"
JEV_MODEL = "jev-1.14.0"  # pinned: an alias such as jev-latest moves and answers change with it
API_KEY_ENV = "TYPESAFE_API_KEY"
USD_PER_TOKEN = 0.042 / 1e6  # input tokens; output is free
REQUEST_OVERHEAD_TOKENS = 260  # billed once per request, whatever it holds (measured)
QUESTION_OVERHEAD_TOKENS = 8  # per question, on top of its own text (measured)


@dataclass(frozen=True)
class Provider:
    """One decision API: where to send, which key, what it costs. Overheads measured 2026-12-05."""

    url: str
    model: str
    key_env: str
    usd_per_token: float
    request_overhead: int
    question_overhead: int
    usd_per_cached_token: float | None = None  # only OpenAI reports cache reads...
    usd_per_cache_write_token: float | None = None  # ...and writes (30-minute TTL, the only one offered)
    max_questions: int = 400  # OpenAI's limit; the others publish none this low
    max_tokens: int = 48_000  # TypeSafe allows 64,000 and Fastino 65,536; estimates are rough, so stay under
    concurrency: int = 8
    key_optional: bool = False


PROVIDERS = {
    "typesafe": Provider(JEV_URL, JEV_MODEL, API_KEY_ENV, USD_PER_TOKEN, REQUEST_OVERHEAD_TOKENS, QUESTION_OVERHEAD_TOKENS),
    # Beta. The free tier may be used to improve Google's products; use a paid key for private items.
    "gemini": Provider("https://generativelanguage.googleapis.com/v1beta/decisions", "gemini-decision-2",
                       "GEMINI_API_KEY", 0.10 / 1e6, 43, 40, max_questions=1000, max_tokens=200_000),
    # 145 tokens per question makes by="question" costly here; Score allows 2-10 levels only.
    "openai": Provider("https://api.openai.com/v1/decisions", "gpt-6-luna", "OPENAI_API_KEY", 0.10 / 1e6, 5, 145,
                       usd_per_cached_token=0.01 / 1e6, usd_per_cache_write_token=0.125 / 1e6),
    # Speaks TypeSafe's System One format; the item text is billed once, each question about 55 tokens.
    "fastino": Provider("https://api.fastino.ai/v1/systemone", "fastino/GLiDE", "FASTINO_API_KEY", 0.04 / 1e6, 0, 55),
    # A model you serve yourself, e.g. `hindsight-decision serve hs-decide-1-flash --engine mlx`. One request at a time.
    "local": Provider("http://127.0.0.1:8000/v1/systemone", "hs-decide-1-flash", "LOCAL_DECISION_API_KEY", 0.0, 0, 0,
                      concurrency=1, key_optional=True),
}
DEFAULT_PROVIDER = "typesafe"
SYSTEM_ONE = {"typesafe", "fastino", "local"}  # providers that take TypeSafe's request shape unchanged
CHARS_PER_TOKEN = 4.0  # English prose (measured on X posts); used only for estimates
ITEMS_PER_REQUEST = 100  # one question per item, as TypeSafe's search cookbook packs them
MAX_OPTION_NAME_CHARS = 128  # Gemini's limit
NONE_WIRE_NAME = "uncategorized"  # how the abstention option reads to the model; Gemini warns against "none_of_the_above"
NEW_CATEGORY_WIRE_NAME = "needs_new_category"  # substantive item that fits no listed category well


@dataclass(frozen=True)
class CutoffProfile:
    """Calibrated acceptance thresholds for one (provider, mode) combination."""

    accept: float
    secondary_accept: float
    doubtful_below: float
    new_category_accept: float = 0.40


# Calibrated per-provider / per-mode defaults (LD-28, LD-40, DR-12).
# Choice softmax sums to 1.0, so secondary_accept MUST be decoupled from noul's 0.85.
CUTOFF_REGISTRY: dict[tuple[str, str], CutoffProfile] = {
    ("typesafe", "noul"): CutoffProfile(accept=0.80, secondary_accept=0.85, doubtful_below=0.90, new_category_accept=0.50),
    ("typesafe", "choice"): CutoffProfile(accept=0.50, secondary_accept=0.25, doubtful_below=0.70, new_category_accept=0.40),
    ("fastino", "noul"): CutoffProfile(accept=0.80, secondary_accept=0.85, doubtful_below=0.90, new_category_accept=0.50),
    ("fastino", "choice"): CutoffProfile(accept=0.50, secondary_accept=0.25, doubtful_below=0.70, new_category_accept=0.40),
    ("gemini", "noul"): CutoffProfile(accept=0.80, secondary_accept=0.85, doubtful_below=0.90, new_category_accept=0.50),
    ("gemini", "choice"): CutoffProfile(accept=0.50, secondary_accept=0.25, doubtful_below=0.70, new_category_accept=0.40),
    ("openai", "noul"): CutoffProfile(accept=0.90, secondary_accept=0.92, doubtful_below=0.95, new_category_accept=0.50),
    ("openai", "choice"): CutoffProfile(accept=0.60, secondary_accept=0.25, doubtful_below=0.80, new_category_accept=0.40),
    ("local", "noul"): CutoffProfile(accept=0.80, secondary_accept=0.85, doubtful_below=0.90, new_category_accept=0.50),
    ("local", "choice"): CutoffProfile(accept=0.50, secondary_accept=0.25, doubtful_below=0.70, new_category_accept=0.40),
}


def get_cutoffs(provider: str = DEFAULT_PROVIDER, kind: Literal["noul", "choice"] = "noul", n_options: int | None = None) -> CutoffProfile:
    """Return calibrated cutoffs for ``(provider, kind)`` with gentle scaling for large choice option sets."""
    base = CUTOFF_REGISTRY.get((provider, kind)) or CUTOFF_REGISTRY[(DEFAULT_PROVIDER, kind)]
    if kind == "choice" and n_options is not None and n_options > 50:
        return CutoffProfile(
            accept=round(max(0.35, base.accept - 0.10), 4),
            secondary_accept=round(max(0.18, base.secondary_accept - 0.05), 4),
            doubtful_below=round(max(0.55, base.doubtful_below - 0.10), 4),
            new_category_accept=base.new_category_accept,
        )
    return base
TIMEOUT_S = 120.0
MAX_RETRIES = 5
BACKOFF_FIRST_S = 0.5
BACKOFF_MAX_S = 30.0

# Shape "question": the question is the state, each item is one Noul/Score whose instructions hold the item.
ITEM_FRAME = {
    "noul": "The answer to the question in the state is yes for this item.",
    "score": "Rate this item on the question in the state.",
}


@dataclass(frozen=True)
class Question:
    """What to ask about an item.

    noul    yes or no; ``true`` and ``false`` say what each means
    choice  pick one of ``options``, {option id: one-line description}. ``option_names`` maps an id to the readable
            name the model sees, e.g. a category path; without it the id itself is sent
    score   ``levels`` describes each step, lowest first
    """

    kind: Literal["noul", "choice", "score"]
    instructions: str
    true: str | None = None
    false: str | None = None
    options: Mapping[str, str] | None = None
    levels: tuple[str, ...] = ()
    option_names: Mapping[str, str] | None = None

    def __post_init__(self):
        if self.kind not in ("noul", "choice", "score"):
            raise ValueError(f"unknown question kind {self.kind!r}")
        if (self.kind == "choice") != bool(self.options) or (self.kind == "score") != bool(self.levels):
            raise ValueError("a choice has options, a score has levels, and neither has the other's")
        if self.kind == "choice" and not 2 <= len(self.options) <= MAX_CHOICE_OPTIONS:
            raise ValueError(f"a choice takes 2 to {MAX_CHOICE_OPTIONS} options, not {len(self.options)}; shortlist first")
        if self.kind == "score" and len(self.levels) < 2:
            raise ValueError("a score needs at least 2 levels")

    def wire_names(self) -> dict[str, str]:
        """{option id: the name sent}: readable, short enough and unique. The same question always gets the same names."""
        given = self.option_names or {}
        opts = self.options or {}
        # synthetic abstention options keep their plain names (disambiguated against each other first,
        # uncategorized winning ties), so a category called the same is the one to get a number
        reserved: dict[str, str] = {}
        used: set[str] = set()
        for key, default in ((NONE_CHOICE_KEY, NONE_WIRE_NAME), (NEW_CATEGORY_CHOICE_KEY, NEW_CATEGORY_WIRE_NAME)):
            if key not in opts:
                continue
            full = given.get(key) or default
            name, n = full[-MAX_OPTION_NAME_CHARS:], 1
            while name.casefold() in used:
                n += 1
                suffix = f" ({n})"
                name = full[-(MAX_OPTION_NAME_CHARS - len(suffix)) :] + suffix
            reserved[key] = name
            used.add(name.casefold())
        names = {}
        for option in opts:
            if option in reserved:
                names[option] = reserved[option]
                continue
            full = given.get(option) or option
            name, n = full[-MAX_OPTION_NAME_CHARS:], 1  # the end of a path is its most specific part
            while name.casefold() in used:  # names that differ only in case look the same to a model
                n += 1
                suffix = f" ({n})"
                name = full[-(MAX_OPTION_NAME_CHARS - len(suffix)) :] + suffix
            used.add(name.casefold())
            names[option] = name
        return names

    def validate_wire_names(self) -> list[str]:
        """Return advisory warnings if any option name exceeds 128 chars (tail-truncated) or required collision disambiguation."""
        if self.kind != "choice":
            return []
        given = self.option_names or {}
        opts = self.options or {}
        wired = self.wire_names()
        warnings_out: list[str] = []
        for option in opts:
            if option in (NONE_CHOICE_KEY, NEW_CATEGORY_CHOICE_KEY):
                continue
            full = given.get(option) or option
            if len(full) > MAX_OPTION_NAME_CHARS:
                warnings_out.append(
                    f"option {option!r} name ({len(full)} chars) exceeds {MAX_OPTION_NAME_CHARS} chars; tail-truncated to {wired[option]!r}"
                )
            elif wired[option] != full:
                warnings_out.append(f"option {option!r} name {full!r} collided and was disambiguated to {wired[option]!r}")
        return warnings_out

    def criteria(self):
        """The API's ``criteria`` field, or None when the instructions stand alone."""
        if self.kind == "score":
            return list(self.levels)
        if self.kind == "choice":
            return {name: self.options[option] for option, name in self.wire_names().items()}
        return {"true": self.true, "false": self.false} if self.true and self.false else None


@dataclass
class Spend:
    requests: int = 0
    input_tokens: int = 0
    usd: float = 0.0
    asked: int = 0  # questions sent
    cached: int = 0  # questions answered from the cache

    def __add__(self, other: "Spend") -> "Spend":
        return Spend(*(getattr(self, f) + getattr(other, f) for f in ("requests", "input_tokens", "usd", "asked", "cached")))


Pair = tuple[Question, object, str]  # (question, item id, the exact text Jev reads)


class BudgetExceeded(RuntimeError):
    """The estimate is over ``max_usd``. Nothing was sent."""

    def __init__(self, estimate: Spend, max_usd: float):
        super().__init__(f"estimated ${estimate.usd:.4f} for {estimate.asked} questions, over the limit of ${max_usd:.4f}; nothing was sent")
        self.estimate = estimate


class JevError(RuntimeError):
    """A request failed for good. ``partial`` holds what the other requests of the call returned
    (answers with None for the failed ones, and the spend), so paid answers are not lost."""

    partial: tuple[list, Spend] | None = None


def _plan(pairs: Sequence[Pair], by: str, prov: Provider = PROVIDERS[DEFAULT_PROVIDER]) -> list[tuple[object, dict, list[int]]]:
    """Pack pairs into requests: (state, questions, index of each question's pair).

    by="question": one request per question and up to ITEMS_PER_REQUEST items; cheapest when
        a question is asked of many items (about text + 17 tokens per item).
    by="item": one request per item with all its questions; the item's text is billed once,
        cheapest when an item gets several long questions (label scoring).
    """
    if by not in ("question", "item"):
        raise ValueError('by must be "question" or "item"')
    if by == "question" and any(q.kind == "choice" for q, _, _ in pairs):
        raise ValueError('ask a choice with by="item": by="question" would send every option again for each item')
    buckets: dict = {}
    for i, (q, item_id, text) in enumerate(pairs):
        buckets.setdefault(q if by == "question" else (item_id, text), []).append(i)

    plans, sizes = [], {}  # sizes: characters of each question as sent, worked out once
    for key, idxs in buckets.items():
        if by == "question":
            criteria = len(json.dumps(key.criteria(), ensure_ascii=False)) if key.kind == "noul" and key.criteria() else 0
            repeated = 0 if any(prov is PROVIDERS[name] for name in SYSTEM_ONE) else criteria  # _plain copies them into every question
            shared, frame = (len(key.instructions) + criteria) / CHARS_PER_TOKEN, len(json.dumps(_body(key, "", by), ensure_ascii=False)) + repeated
        else:
            shared, frame = len(key[1]) / CHARS_PER_TOKEN, 0
        chunk, tokens = [], shared
        for i in idxs:
            q, _, text = pairs[i]
            if by == "item" and id(q) not in sizes:
                sizes[id(q)] = len(json.dumps(_body(q, text, by), ensure_ascii=False))
            cost = (frame + len(text) if by == "question" else sizes[id(q)]) / CHARS_PER_TOKEN + 40
            if chunk and (tokens + cost > prov.max_tokens or len(chunk) >= prov.max_questions
                          or (by == "question" and len(chunk) >= ITEMS_PER_REQUEST)):
                plans.append((key, chunk))
                chunk, tokens = [], shared
            chunk.append(i)
            tokens += cost
        plans.append((key, chunk))

    out = []
    for key, chunk in plans:
        questions = {f"q{n}": _body(pairs[i][0], pairs[i][2], by) for n, i in enumerate(chunk)}
        state = _state(key) if by == "question" else key[1]
        out.append((state, questions, chunk))
    return out


def _body(q: Question, text: str, by: str) -> dict:
    """One question in TypeSafe's shape."""
    body: dict = {"type": q.kind}
    if by == "question":
        body["instructions"] = {"statement" if q.kind == "noul" else "task": ITEM_FRAME[q.kind], "item": text}
    else:
        body["instructions"] = q.instructions
    criteria = q.criteria()
    if criteria and (by == "item" or q.kind == "score"):
        body["criteria"] = criteria  # a yes/no's criteria travel in the state when by="question"
    return body


def _state(q: Question):
    if q.kind == "noul" and q.criteria():
        return {"question": q.instructions, "yes_means": q.true, "no_means": q.false}
    return q.instructions


def estimate(pairs: Sequence[Pair], by: str = "question", provider: str = DEFAULT_PROVIDER, model: str | None = None) -> Spend:
    """What a call would cost, from character counts of the exact rendered wire request. No network. Within about 10%
    on English text for TypeSafe (measured); the other providers' overheads come from a few probe requests."""
    prov = PROVIDERS[provider]
    mdl = model or prov.model
    spend = Spend()
    for state, questions, chunk in _plan(pairs, by, prov):
        body = render_wire_request(provider, mdl, state, questions)
        payload = body["state"] if provider in SYSTEM_ONE else body["input"]
        qs = body["questions"]
        q_chars = sum(len(json.dumps(q, ensure_ascii=False)) for q in (qs.values() if isinstance(qs, dict) else qs))
        chars = len(json.dumps(payload, ensure_ascii=False)) + q_chars
        spend.requests += 1
        spend.asked += len(chunk)
        spend.input_tokens += int(prov.request_overhead + chars / CHARS_PER_TOKEN + prov.question_overhead * len(chunk))
    # errs high for OpenAI: any shared input may be billed as a cache write, the dearer rate, so --max-usd holds
    spend.usd = spend.input_tokens * max(prov.usd_per_token, prov.usd_per_cache_write_token or 0.0)
    return spend


# OpenAI refused bare statements ("This item is about X.") on some items in a 2026-12-05 probe; asked as a question it answers.
OPENAI_PREDICATE_PREFIX = "Is this statement true of the input? "
# by="question" for Gemini and OpenAI: TypeSafe's frame talks about "the state", and OpenAI refused or
# misread it; this wording answered cleanly in the same probe.
PLAIN_ITEM_FRAME = {"noul": "Does the check in the input hold for this item?", "score": "Rate this item on the question in the input."}


def _plain(state, questions: dict) -> tuple[str, dict, bool]:
    """Plain-text input and questions for Gemini and OpenAI, and whether the by="question" frame was used.
    A Noul's yes/no criteria move from the shared input into each question: with them in the input,
    OpenAI said a recipe was "about making video games" (0.95); per question it said 0.00."""
    if not any(isinstance(q["instructions"], dict) for q in questions.values()):
        return state, questions, False
    crit = None
    if isinstance(state, dict):  # a Noul with criteria
        state, crit = state["question"], {"true": state["yes_means"], "false": state["no_means"]}
    kind = next(iter(questions.values()))["type"]
    text = f"{'Check' if kind == 'noul' else 'Question'}: {state}"
    out = {}
    for k, q in questions.items():
        q = {**q, "instructions": f"{PLAIN_ITEM_FRAME[q['type']]}\nItem: {q['instructions']['item']}"}
        if crit:
            q["criteria"] = crit
        out[k] = q
    return text, out, True


def render_wire_request(provider: str, model: str, state, questions: dict) -> dict:
    """Single authoritative wire renderer shared across preview, cost estimation, cache key, and live dispatch."""
    if provider in SYSTEM_ONE:
        return {"model": model, "state": state, "questions": questions}
    text, questions, framed = _plain(state, questions)
    if provider == "gemini":
        out = {}
        for k, q in questions.items():
            body = {"type": q["type"], "instructions": q["instructions"]}
            c = q.get("criteria")
            if q["type"] == "noul" and c:
                body["criteria"] = {"true_description": c["true"], "false_description": c["false"]}
            elif c:
                body["criteria"] = c
            out[k] = body
        return {"model": model, "input": text, "questions": out}
    out = []  # openai: a list of named questions; Noul criteria go into the instructions
    for k, q in questions.items():
        c = q.get("criteria")
        if q["type"] == "noul":
            body = q["instructions"] if framed else OPENAI_PREDICATE_PREFIX + q["instructions"]
            if c:
                body += f"\nYes means: {c['true']}\nNo means: {c['false']}"
            out.append({"type": "predicate", "name": k, "instructions": body})
        elif q["type"] == "choice":
            out.append({"type": "choice", "name": k, "instructions": q["instructions"],
                        "choices": [{"value": name, "description": description} for name, description in c.items()]})
        else:
            out.append({"type": "score", "name": k, "instructions": q["instructions"], "levels": [{"label": lv} for lv in c]})
    return {"model": model, "input": text, "questions": out}


_request = render_wire_request  # internal alias preserved for compatibility


def _answers(data: dict) -> dict:
    """Answers keyed by question id; OpenAI returns a list carrying each question's name."""
    a = data["answers"]
    return {x["name"]: x for x in a} if isinstance(a, list) else a


def _usage(prov: Provider, usage: dict) -> tuple[int, float]:
    """Billed input tokens and their USD. OpenAI counts cache reads and writes inside input_tokens."""
    tokens = int(usage.get("input_tokens") or usage.get("total_input_tokens") or 0)
    details = usage.get("input_tokens_details") or {}
    read = int(details.get("cached_tokens") or 0) if prov.usd_per_cached_token else 0
    write = int(details.get("cache_write_tokens") or 0) if prov.usd_per_cache_write_token else 0
    return tokens, ((tokens - read - write) * prov.usd_per_token + read * (prov.usd_per_cached_token or 0.0)
                    + write * (prov.usd_per_cache_write_token or 0.0))


def _probabilities(answer: dict, key: str = "value") -> dict | None:
    """{option or level: probability}. OpenAI sends a list, the others a map; None when they are left out."""
    p = answer.get("probabilities")
    if isinstance(p, list):
        p = {x[key]: x.get("probability") for x in p}
    return p if p and all(isinstance(v, (int, float)) for v in p.values()) else None


def _p(x) -> float:
    """A probability, with rounding noise such as 1.0000001 trimmed. Anything else is a malformed answer."""
    x = float(x)
    if not -0.001 <= x <= 1.001:  # also false for NaN
        raise ValueError(f"not a probability: {x}")
    return min(1.0, max(0.0, x))


def _read(answer: dict | None, question: Question) -> Answer | None:
    """The answer in our terms, or None when there is none to use: a refusal, a missing answer, or an option
    we did not offer. The caller reports those after counting what was paid."""
    if not answer or answer.get("type") == "refusal":
        return None
    confidence = float(answer["confidence"]) if answer.get("confidence") is not None else None
    if question.kind == "noul":
        return Answer(_p(answer["noul"] if "noul" in answer else answer["probability"]), confidence=confidence)
    probabilities = _probabilities(answer)
    if question.kind == "choice":
        option_of = {name: option for option, name in question.wire_names().items()}
        selected = option_of.get(answer["choice"])
        if selected is None or not set(probabilities or ()) <= set(option_of):
            return None
        by_id = {option_of[name]: _p(p) for name, p in probabilities.items()} if probabilities else None
        return Answer(by_id.get(selected) if by_id else None, selected, confidence, by_id)
    levels = tuple(_p(p) for _, p in sorted(probabilities.items(), key=lambda x: int(x[0]))) if probabilities else None
    # Fastino's "score" is the winning level's index; its weighted score, like everyone else's "score", is "expected_level"
    return Answer(_p(float(answer.get("expected_level", answer["score"])) / (len(question.levels) - 1)), confidence=confidence, level_probabilities=levels)


OnAnswers = Callable[[dict[int, Answer]], Awaitable[None]]


class Jev:
    """Access to one decision API. No cache here; see ``ask_cached_async``.

    ``provider`` is "typesafe" (default), "fastino", "gemini", "openai" or "local"; ``model`` and ``url`` default to
    the provider's (``url`` also lets any compatible endpoint stand in).
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        concurrency: int | None = None,
        timeout: float = TIMEOUT_S,
        transport: httpx.AsyncBaseTransport | None = None,  # tests pass httpx.MockTransport
        provider: str = DEFAULT_PROVIDER,
        url: str | None = None,
    ):
        if provider not in PROVIDERS:
            raise JevError(f"unknown provider {provider!r}; choose one of {', '.join(PROVIDERS)}")
        self.provider = provider
        self._prov = PROVIDERS[provider]
        self._key = api_key or os.environ.get(self._prov.key_env)
        if not self._key and not self._prov.key_optional:
            raise JevError(f"{self._prov.key_env} is not set")
        self.model = model or self._prov.model
        self.url = url or self._prov.url
        self.concurrency = concurrency or self._prov.concurrency
        self.timeout = timeout
        self._transport = transport

    @property
    def is_local(self) -> bool:
        """True when the text never leaves this computer, so sensitive items may be asked about."""
        return is_loopback_url(self.url)

    async def _post(self, client: httpx.AsyncClient, state, questions: dict) -> dict:
        """One request with retries. Waits as long as Retry-After says, else doubles the wait with jitter."""
        body = _request(self.provider, self.model, state, questions)
        last = ""
        for attempt in range(MAX_RETRIES + 1):
            try:
                r = await client.post(self.url, json=body)
            except httpx.TransportError as ex:
                last = type(ex).__name__
            else:
                if r.status_code == 200:
                    return r.json()
                last = f"HTTP {r.status_code}: {r.text[:300]}"
                if not worth_retrying(r) or attempt == MAX_RETRIES:
                    break
                retry_after = r.headers.get("retry-after", "")
                if retry_after.replace(".", "", 1).isdigit():
                    await asyncio.sleep(min(BACKOFF_MAX_S, float(retry_after)))
                    continue
            if attempt < MAX_RETRIES:
                await asyncio.sleep(min(BACKOFF_MAX_S, BACKOFF_FIRST_S * 2**attempt) * (0.5 + random.random()))
        raise JevError(f"{self.provider} request failed: {last}")

    async def ask_async(self, pairs: Sequence[Pair], by: str = "question", on_answers: OnAnswers | None = None) -> tuple[list[Answer], Spend]:
        """Answer every (question, item id, text). Returns the answers in the order given, and the spend.

        ``on_answers`` is awaited after each request with {position: answer}, so a caller can store what was paid
        for before the rest has arrived.
        """
        answers: list = [None] * len(pairs)
        spend = Spend()
        gate = asyncio.Semaphore(self.concurrency)
        headers = {"x-goog-api-key": self._key} if self.provider == "gemini" else {"Authorization": f"Bearer {self._key}"} if self._key else {}

        async def run(state, questions, chunk):
            async with gate:
                data = await self._post(client, state, questions)
            tokens, usd = _usage(self._prov, data.get("usage") or {})
            spend.requests += 1
            spend.asked += len(chunk)
            spend.input_tokens += tokens
            spend.usd += usd
            got = _answers(data)
            for n, i in enumerate(chunk):
                try:
                    answers[i] = _read(got.get(f"q{n}"), pairs[i][0])
                except (KeyError, TypeError, ValueError):  # a malformed answer costs its own question, not the request's others
                    answers[i] = None
            if on_answers:
                await on_answers({i: answers[i] for i in chunk if answers[i] is not None})
            refused = sum(answers[i] is None for i in chunk)
            if refused:  # after the spend is counted, so the paid answers survive in err.partial
                raise JevError(f"{self.provider} refused {refused} of {len(chunk)} questions")

        # a proxy from the environment may sit on another computer, so a local service is asked directly
        async with httpx.AsyncClient(headers=headers, timeout=self.timeout, transport=self._transport, trust_env=not self.is_local) as client:
            results = await asyncio.gather(*(run(*p) for p in _plan(pairs, by, self._prov)), return_exceptions=True)
        errors = [r for r in results if isinstance(r, BaseException)]
        if errors:
            err = errors[0] if isinstance(errors[0], JevError) else JevError(repr(errors[0]))
            err.partial = (answers, spend)
            raise err
        return answers, spend

    def ask(self, pairs: Sequence[Pair], by: str = "question") -> tuple[list[Answer], Spend]:
        """``ask_async`` for ordinary code. Inside a running event loop it works but blocks the loop: await ``ask_async`` there."""
        return _run(self.ask_async(pairs, by))


# --- asking through a cache ---------------------------------------------------------------


def cache_key(client, question: Question, text: str, by: str) -> str:
    """Identifies one answer: who was asked, in which layout, and the request exactly as it would be sent for this
    question alone. Any change of wording, criteria, options or text is therefore a new key. The item's id is not
    part of it, so the same text is paid for once."""
    prov = PROVIDERS.get(client.provider)
    state = _state(question) if by == "question" else text
    body = _request(client.provider, client.model, state, {"q0": _body(question, text, by)})
    url = getattr(client, "url", None)
    elsewhere = url if prov and url != prov.url else None  # another server may run another model under the same name
    # stored choice answers name options by id, so the ids belong to the key even though they are not sent
    raw = json.dumps([client.provider, client.model, by, elsewhere, body, list(question.options or ())], ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8", "surrogatepass")).hexdigest()


async def _split(client, pairs: Sequence[Pair], cache: ScoreCache | None, by: str) -> tuple[list[str], dict[str, Answer], list[int]]:
    """Each pair's key, the answers already held, and the positions that still have to be asked (each key once)."""
    if by == "question" and any(q.kind == "choice" for q, _, _ in pairs):
        _plan(pairs, by)  # raises with the explanation
    keys = [cache_key(client, q, text, by) for q, _, text in pairs]
    known = await call(cache.get_many, list(dict.fromkeys(keys))) if cache is not None else {}
    first = {k: i for i, k in reversed(list(enumerate(keys)))}
    return keys, known, sorted(i for k, i in first.items() if k not in known)


async def estimate_uncached_async(client, pairs: Sequence[Pair], cache: ScoreCache | None, by: str = "question") -> Spend:
    """What asking would cost now: only what the cache lacks is counted. ``cached`` says how many are free."""
    _, _, todo = await _split(client, pairs, cache, by)
    spend = estimate([pairs[i] for i in todo], by, client.provider)
    spend.cached = len(pairs) - len(todo)
    return spend


async def ask_cached_async(
    client, pairs: Sequence[Pair], cache: ScoreCache | None = None, by: str = "question", max_usd: float | None = None
) -> tuple[list[Answer], Spend]:
    """Ask only what the cache does not hold. Answers are stored as each request returns, so an interrupted or
    failed run keeps everything it paid for. With ``max_usd`` an estimate above it raises before anything is sent."""
    keys, known, todo = await _split(client, pairs, cache, by)
    asked = [pairs[i] for i in todo]
    if max_usd is not None and todo:
        expected = estimate(asked, by, client.provider)
        if expected.usd > max_usd:
            raise BudgetExceeded(expected, max_usd)

    async def store(new: dict[int, Answer]) -> None:
        fresh = {keys[todo[n]]: a for n, a in new.items()}
        known.update(fresh)
        if cache is not None and fresh:
            await call(cache.put_many, {k: (client.provider, client.model, by, a) for k, a in fresh.items()})

    spend = Spend()
    if todo:
        try:
            _, spend = await client.ask_async(asked, by, on_answers=store)
        except JevError as err:
            if err.partial:
                err.partial[1].cached = len(pairs) - len(todo)
                err.partial = ([known.get(k) for k in keys], err.partial[1])
            raise
    spend.cached = len(pairs) - len(todo)
    return [known[k] for k in keys], spend


def _run_cached(function, cache, /, *args, **kwargs):
    """The plain twins below. An async cache belongs to the loop it was opened on, so it cannot follow us to a new thread."""
    if cache is not None and is_async(cache):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError(f"this cache is async and an event loop is running: await {function.__name__}() instead")
    return _run(function(*args, **kwargs))


def estimate_uncached(client, pairs: Sequence[Pair], cache: ScoreCache | None, by: str = "question") -> Spend:
    """``estimate_uncached_async`` for ordinary code."""
    return _run_cached(estimate_uncached_async, cache, client, pairs, cache, by)


def ask_cached(client, pairs: Sequence[Pair], cache: ScoreCache | None = None, by: str = "question", max_usd: float | None = None) -> tuple[list[Answer], Spend]:
    """``ask_cached_async`` for ordinary code."""
    return _run_cached(ask_cached_async, cache, client, pairs, cache, by, max_usd)
