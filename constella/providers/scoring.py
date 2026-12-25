"""One scoring round: ask a decision API about each item's candidate categories and facet values.

The result feeds ``constella.core.assign``; nothing is accepted or rejected here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from constella.core.models import NEW_CATEGORY_CHOICE_KEY, NONE_CHOICE_KEY, Criterion, Item
from constella.core.taxonomy import Taxonomy
from constella.core.text import scoring_text, text_hash
from constella.providers.cache import ScoreCache
from constella.providers.jev import JevError, Question, Spend, _run_cached, ask_cached_async, estimate_uncached_async

LAYOUT = "item"  # one request per item: its text is billed once for all of its questions
# This wording is what the 0.80 cut-off was measured with.
CATEGORY_TRUE = "A reasonable person would look for this item under that path."
CATEGORY_FALSE = "The path does not describe this item."
VALUE_TRUE = "The definition describes this item."
VALUE_FALSE = "The definition does not describe this item."
CHOICE_INSTRUCTIONS = "Which category does this item belong under?"


@dataclass
class ScoreRun:
    """What came back. Pass ``scores``, ``choice_selections`` and ``classification_hashes`` to ``assign``."""

    scores: dict[str, dict[str, float]] = field(default_factory=dict)
    choice_selections: dict[str, str] = field(default_factory=dict)
    new_category_scores: dict[str, float] = field(default_factory=dict)
    classification_hashes: dict[str, str] = field(default_factory=dict)  # only for items whose every question was answered
    withheld_ids: list[str] = field(default_factory=list)  # sensitive, and the provider is not on this computer
    failed_ids: list[str] = field(default_factory=list)  # at least one question got no answer; asking again retries only those
    spend: Spend = field(default_factory=Spend)


def criterion_question(criterion: Criterion) -> Question:
    """The yes/no question for one category or facet value. A scorer reads literally, so the name and the description are both in it."""
    if criterion.kind == "category":
        return Question("noul", f'Does this item belong under "{criterion.path_or_slug}"? Definition: {criterion.description}', CATEGORY_TRUE, CATEGORY_FALSE)
    facet, value = criterion.path_or_slug.split("/", 1)
    return Question("noul", f'Is the {facet} of this item "{value}"? Definition: {criterion.description}', VALUE_TRUE, VALUE_FALSE)


def _questions(items: Sequence[Item], taxonomy: Taxonomy, shortlist: Mapping[str, Sequence[str]] | None, kind: str, include_new_category: bool = True):
    """(question, item id, text) for every question, and the criterion each yes/no is about (None for a choice)."""
    if kind not in ("noul", "choice"):
        raise ValueError('kind must be "noul" or "choice"')
    criteria = {c.target_stable_id: c for c in taxonomy.to_criteria()}
    asked = {sid: criterion_question(c) for sid, c in criteria.items()}
    choices: dict[tuple[str, ...], Question] = {}
    pairs, about = [], []
    for item in items:
        targets = list(criteria) if shortlist is None else list(dict.fromkeys(shortlist.get(item.id, ())))
        unknown = [t for t in targets if t not in criteria]
        if unknown:
            raise ValueError(f"the shortlist of item {item.id!r} names {unknown[0]!r}, which is not a scorable category or facet value")
        text = scoring_text(item)
        if kind == "choice":
            categories = tuple(t for t in targets if criteria[t].kind == "category")
            if categories:
                if categories not in choices:
                    options = taxonomy.to_choice_options(targets=categories, include_new_category=include_new_category)
                    choices[categories] = Question("choice", CHOICE_INSTRUCTIONS, options=options, option_names={t: criteria[t].path_or_slug for t in categories})
                pairs.append((choices[categories], item.id, text))
                about.append(None)
            targets = [t for t in targets if criteria[t].kind != "category"]  # facets stay yes/no: several may hold
        for t in targets:
            pairs.append((asked[t], item.id, text))
            about.append(t)
    return pairs, about


def _sendable(client, items: Sequence[Item]) -> tuple[list[Item], list[str]]:
    if client.is_local:
        return list(items), []
    return [i for i in items if not i.sensitive], [i.id for i in items if i.sensitive]


async def score_items_async(
    client,
    items: Sequence[Item],
    taxonomy: Taxonomy,
    *,
    shortlist: Mapping[str, Sequence[str]] | None = None,
    kind: Literal["noul", "choice"] = "noul",
    cache: ScoreCache | None = None,
    max_usd: float | None = None,
    include_new_category: bool = True,
) -> ScoreRun:
    """Ask about each item's candidates and collect the probabilities.

    ``shortlist`` is {item id: [stable id, ...]} (see ``shortlist_criteria``); None asks about everything.
    ``kind="choice"`` asks one question per item, "which category, or none?", instead of a yes/no per category.
    Sensitive items are left out unless the provider runs on this computer. A question that gets no answer
    marks its item in ``failed_ids`` and does not stop the rest; if nothing at all came back the error is raised.
    """
    sendable, withheld = _sendable(client, items)
    pairs, about = _questions(sendable, taxonomy, shortlist, kind, include_new_category)
    run = ScoreRun(scores={i.id: {} for i in items}, withheld_ids=withheld)
    if not pairs:
        return run
    try:
        answers, run.spend = await ask_cached_async(client, pairs, cache, LAYOUT, max_usd)
    except JevError as err:
        if not err.partial or not any(err.partial[0]):
            raise
        answers, run.spend = err.partial
    failed = {}
    for (_, item_id, text), target, answer in zip(pairs, about, answers):
        if answer is None:
            failed[item_id] = True
            continue
        run.classification_hashes[item_id] = text_hash(text)
        if target is not None:
            run.scores[item_id][target] = answer.value
        else:
            run.choice_selections[item_id] = answer.selected
            probs = answer.option_probabilities or {}
            if NEW_CATEGORY_CHOICE_KEY in probs:
                run.new_category_scores[item_id] = probs[NEW_CATEGORY_CHOICE_KEY]
            run.scores[item_id].update({k: p for k, p in probs.items() if k not in (NONE_CHOICE_KEY, NEW_CATEGORY_CHOICE_KEY)})
    run.failed_ids = list(failed)
    for item_id in failed:  # not read in full: without a hash it is asked again, and is not taken for "nothing fits"
        run.classification_hashes.pop(item_id, None)
    return run


async def estimate_items_async(client, items: Sequence[Item], taxonomy: Taxonomy, *, shortlist=None, kind="noul", cache=None, include_new_category: bool = True) -> Spend:
    """What ``score_items`` would cost now, given what the cache already holds. Sends nothing."""
    pairs, _ = _questions(_sendable(client, items)[0], taxonomy, shortlist, kind, include_new_category)
    return await estimate_uncached_async(client, pairs, cache, LAYOUT)


def score_items(client, items: Sequence[Item], taxonomy: Taxonomy, *, cache: ScoreCache | None = None, **kwargs) -> ScoreRun:
    """``score_items_async`` for ordinary code."""
    return _run_cached(score_items_async, cache, client, items, taxonomy, cache=cache, **kwargs)


def estimate_items(client, items: Sequence[Item], taxonomy: Taxonomy, *, cache: ScoreCache | None = None, **kwargs) -> Spend:
    """``estimate_items_async`` for ordinary code."""
    return _run_cached(estimate_items_async, cache, client, items, taxonomy, cache=cache, **kwargs)
