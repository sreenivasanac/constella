"""One scoring round: ask a decision API about each item's candidate categories and facet values.

The result feeds ``constella.core.assign``; nothing is accepted or rejected here.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from constella.core.models import NEW_CATEGORY_CHOICE_KEY, NONE_CHOICE_KEY, Criterion, Item
from constella.core.taxonomy import Taxonomy
from constella.core.text import scoring_text, text_hash
from constella.providers.cache import ScoreCache
from constella.providers.jev import (
    CHARS_PER_TOKEN,
    PROVIDERS,
    JevError,
    Question,
    Spend,
    _plan,
    _run_cached,
    ask_cached_async,
    estimate_uncached_async,
    render_wire_request,
)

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


@dataclass(frozen=True)
class PromptPreview:
    """Artifact-backed exact wire-prompt preview generated through the single authoritative wire renderer."""

    provider: str
    model: str
    kind: str
    layout: str
    manifest_json: str
    manifest_hash: str
    total_bytes: int
    estimated_tokens: int
    request_count: int
    option_count: int
    excerpt: str
    wire_name_warnings: tuple[str, ...] = ()


def criterion_question(criterion: Criterion) -> Question:
    """The yes/no question for one category or facet value. A scorer reads literally, so the name and the description are both in it."""
    if criterion.kind == "category":
        return Question("noul", f'Does this item belong under "{criterion.path_or_slug}"? Definition: {criterion.description}', CATEGORY_TRUE, CATEGORY_FALSE)
    facet, value = criterion.path_or_slug.split("/", 1)
    return Question("noul", f'Is the {facet} of this item "{value}"? Definition: {criterion.description}', VALUE_TRUE, VALUE_FALSE)


def _questions(
    items: Sequence[Item],
    taxonomy: Taxonomy,
    shortlist: Mapping[str, Sequence[str]] | None,
    kind: str,
    include_new_category: bool = True,
    *,
    allow_containers: bool = False,
):
    """(question, item id, text) for every question, and the criterion each yes/no is about (None for a choice).

    ``allow_containers=True`` includes non-scorable category containers (needed for Arm B Coarse->Fine Step 1).
    """
    if kind not in ("noul", "choice"):
        raise ValueError('kind must be "noul" or "choice"')
    scope = "all" if allow_containers else "scorable"
    criteria = {c.target_stable_id: c for c in taxonomy.to_criteria(scope)}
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
                    options = taxonomy.to_choice_options(
                        scope="all" if allow_containers else "scorable",
                        targets=categories,
                        include_new_category=include_new_category,
                    )
                    choices[categories] = Question("choice", CHOICE_INSTRUCTIONS, options=options, option_names={t: criteria[t].path_or_slug for t in categories})
                pairs.append((choices[categories], item.id, text))
                about.append(None)
            targets = [t for t in targets if criteria[t].kind != "category"]  # facets stay yes/no: several may hold
        for t in targets:
            pairs.append((asked[t], item.id, text))
            about.append(t)
    return pairs, about


def preview_prompts(
    client,
    items: Sequence[Item],
    taxonomy: Taxonomy,
    *,
    shortlist: Mapping[str, Sequence[str]] | None = None,
    kind: Literal["noul", "choice"] = "noul",
    include_new_category: bool = True,
    allow_containers: bool = False,
    max_items: int = 3,
    excerpt_chars: int = 1200,
) -> PromptPreview:
    """Render the exact wire request JSON for up to ``max_items`` sendable items using the shared wire renderer.

    Produces a full JSON manifest suitable for saving as a run artifact plus a compact excerpt & SHA-256 hash
    for MCP tool replies.
    """
    sendable, _ = _sendable(client, items)
    sample_items = list(sendable[: max(1, max_items)])
    pairs, _ = _questions(sample_items, taxonomy, shortlist, kind, include_new_category, allow_containers=allow_containers)
    prov = PROVIDERS[client.provider]
    wire_warnings: list[str] = []
    seen_q: set[int] = set()
    option_count = 0
    for q, _, _ in pairs:
        if id(q) not in seen_q:
            seen_q.add(id(q))
            wire_warnings.extend(q.validate_wire_names())
            if q.kind == "choice" and q.options:
                option_count = max(option_count, len(q.options))
    requests = [
        render_wire_request(client.provider, client.model, state, questions)
        for state, questions, _ in _plan(pairs, LAYOUT, prov)
    ]
    manifest_json = json.dumps(
        {
            "provider": client.provider,
            "model": client.model,
            "kind": kind,
            "layout": LAYOUT,
            "sample_item_ids": [i.id for i in sample_items],
            "requests": requests,
        },
        ensure_ascii=False,
        indent=2,
    )
    digest = hashlib.sha256(manifest_json.encode("utf-8", "surrogatepass")).hexdigest()
    total_bytes = len(manifest_json.encode("utf-8"))
    est_tokens = int(len(manifest_json) / CHARS_PER_TOKEN)
    excerpt = manifest_json[:excerpt_chars] + ("…" if len(manifest_json) > excerpt_chars else "")
    return PromptPreview(
        provider=client.provider,
        model=client.model,
        kind=kind,
        layout=LAYOUT,
        manifest_json=manifest_json,
        manifest_hash=digest,
        total_bytes=total_bytes,
        estimated_tokens=est_tokens,
        request_count=len(requests),
        option_count=option_count,
        excerpt=excerpt,
        wire_name_warnings=tuple(dict.fromkeys(wire_warnings)),
    )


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
    allow_containers: bool = False,
) -> ScoreRun:
    """Ask about each item's candidates and collect the probabilities.

    ``shortlist`` is {item id: [stable id, ...]} (see ``shortlist_criteria``); None asks about everything.
    ``kind="choice"`` asks one question per item, "which category, or none?", instead of a yes/no per category.
    Sensitive items are left out unless the provider runs on this computer. A question that gets no answer
    marks its item in ``failed_ids`` and does not stop the rest; if nothing at all came back the error is raised.
    """
    sendable, withheld = _sendable(client, items)
    pairs, about = _questions(sendable, taxonomy, shortlist, kind, include_new_category, allow_containers=allow_containers)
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


async def estimate_items_async(
    client,
    items: Sequence[Item],
    taxonomy: Taxonomy,
    *,
    shortlist=None,
    kind="noul",
    cache=None,
    include_new_category: bool = True,
    allow_containers: bool = False,
) -> Spend:
    """What ``score_items`` would cost now, given what the cache already holds. Sends nothing."""
    pairs, _ = _questions(_sendable(client, items)[0], taxonomy, shortlist, kind, include_new_category, allow_containers=allow_containers)
    return await estimate_uncached_async(client, pairs, cache, LAYOUT)


async def score_coarse_to_fine_async(
    client,
    items: Sequence[Item],
    taxonomy: Taxonomy,
    *,
    step1_targets: Sequence[str] | None = None,
    step1_accept: float = 0.50,
    step2_kind: Literal["noul", "choice"] = "choice",
    cache: ScoreCache | None = None,
    max_usd: float | None = None,
    include_new_category: bool = True,
) -> ScoreRun:
    """Arm B (2-step Coarse->Fine): Step 1 runs multi-label ``noul`` over top-level/coarse branches (including
    non-scorable containers) so cross-branch secondaries survive; Step 2 expands matching branches' scorable
    descendants and scores them with ``step2_kind``."""
    tree = taxonomy.tree
    roots = list(step1_targets) if step1_targets is not None else [c.stable_id for c in tree.children_of(None) if c.status != "rejected"]
    if not roots:
        return ScoreRun(scores={i.id: {} for i in items})

    step1_shortlist = {i.id: roots for i in items}
    step1 = await score_items_async(
        client,
        items,
        taxonomy,
        shortlist=step1_shortlist,
        kind="noul",
        cache=cache,
        max_usd=max_usd,
        allow_containers=True,
    )

    # Precompute scorable descendants for each coarse node
    scorable_by_branch: dict[str, list[str]] = {}
    for root_id in roots:
        members: list[str] = []
        root_node = tree.by_id[root_id]
        if root_node.scorable and root_node.status != "rejected":
            members.append(root_id)
        for c in tree.categories:
            if c.scorable and c.status != "rejected" and root_id in tree.ancestors_of(c.stable_id):
                members.append(c.stable_id)
        scorable_by_branch[root_id] = members

    step2_shortlist: dict[str, list[str]] = {}
    step2_items: list[Item] = []
    for item in items:
        row = step1.scores.get(item.id, {})
        matched_roots = [r for r in roots if row.get(r, 0.0) >= step1_accept]
        expanded = list(dict.fromkeys(sid for r in matched_roots for sid in scorable_by_branch.get(r, ())))
        if expanded:
            step2_shortlist[item.id] = expanded
            step2_items.append(item)

    remaining_usd = None if max_usd is None else max(0.0, max_usd - step1.spend.usd)
    if not step2_items:
        return step1

    step2 = await score_items_async(
        client,
        step2_items,
        taxonomy,
        shortlist=step2_shortlist,
        kind=step2_kind,
        cache=cache,
        max_usd=remaining_usd,
        include_new_category=include_new_category,
    )

    merged_scores: dict[str, dict[str, float]] = {i.id: {} for i in items}
    for item in items:
        # Keep scorable Step-1 scores only for items that had no deeper expansion, or merge Step-2 on top
        s1_scorable = {k: v for k, v in step1.scores.get(item.id, {}).items() if tree.by_id.get(k) and tree.by_id[k].scorable}
        merged_scores[item.id] = {**s1_scorable, **step2.scores.get(item.id, {})}
    merged_hashes = {**step1.classification_hashes, **step2.classification_hashes}
    failed = list(dict.fromkeys([*step1.failed_ids, *step2.failed_ids]))
    for fid in failed:
        merged_hashes.pop(fid, None)
    return ScoreRun(
        scores=merged_scores,
        choice_selections=dict(step2.choice_selections),
        new_category_scores=dict(step2.new_category_scores),
        classification_hashes=merged_hashes,
        withheld_ids=list(dict.fromkeys([*step1.withheld_ids, *step2.withheld_ids])),
        failed_ids=failed,
        spend=step1.spend + step2.spend,
    )


async def score_hybrid_async(
    client,
    items: Sequence[Item],
    taxonomy: Taxonomy,
    *,
    top_k: int = 5,
    shortlist: Mapping[str, Sequence[str]] | None = None,
    cache: ScoreCache | None = None,
    max_usd: float | None = None,
    include_new_category: bool = True,
) -> ScoreRun:
    """Arm D (Hybrid): Step 1 runs ``choice`` (full-tree or shortlisted) to pick the top-``top_k`` candidate
    categories per item; Step 2 runs cheap independent ``noul`` verification on those candidates so primary and
    secondary placements are evaluated without softmax dilution."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    step1 = await score_items_async(
        client,
        items,
        taxonomy,
        shortlist=shortlist,
        kind="choice",
        cache=cache,
        max_usd=max_usd,
        include_new_category=include_new_category,
    )
    verify_shortlist: dict[str, list[str]] = {}
    verify_items: list[Item] = []
    category_ids = taxonomy.tree.by_id
    for item in items:
        row = step1.scores.get(item.id, {})
        # Rank only category candidates so high-confidence facet values never displace categories
        cat_scores = [(sid, p) for sid, p in row.items() if sid in category_ids]
        ranked = [sid for sid, _ in sorted(cat_scores, key=lambda x: (-x[1], x[0]))[:top_k]]
        if not ranked:
            sel = step1.choice_selections.get(item.id)
            if sel and sel not in (NONE_CHOICE_KEY, NEW_CATEGORY_CHOICE_KEY) and sel in category_ids:
                ranked = [sel]
        if ranked:
            verify_shortlist[item.id] = ranked
            verify_items.append(item)

    remaining_usd = None if max_usd is None else max(0.0, max_usd - step1.spend.usd)
    if not verify_items:
        return step1

    step2 = await score_items_async(
        client,
        verify_items,
        taxonomy,
        shortlist=verify_shortlist,
        kind="noul",
        cache=cache,
        max_usd=remaining_usd,
    )
    merged_hashes = {**step1.classification_hashes, **step2.classification_hashes}
    failed = list(dict.fromkeys([*step1.failed_ids, *step2.failed_ids]))
    for fid in failed:
        merged_hashes.pop(fid, None)
    merged_scores: dict[str, dict[str, float]] = {}
    for item in items:
        # Preserve independent facet scores from Step 1 alongside Step 2's verified category noul scores
        facet_scores = {k: v for k, v in step1.scores.get(item.id, {}).items() if k not in category_ids}
        merged_scores[item.id] = {**facet_scores, **step2.scores.get(item.id, {})}
    # Keep choice_selections only for items that abstained and were not verified in Step 2, so Step 2 noul scores govern placement
    verified_set = set(verify_shortlist)
    kept_choices = {k: v for k, v in step1.choice_selections.items() if k not in verified_set or v in (NONE_CHOICE_KEY, NEW_CATEGORY_CHOICE_KEY)}
    return ScoreRun(
        scores=merged_scores,
        choice_selections=kept_choices,
        new_category_scores=dict(step1.new_category_scores),
        classification_hashes=merged_hashes,
        withheld_ids=list(dict.fromkeys([*step1.withheld_ids, *step2.withheld_ids])),
        failed_ids=failed,
        spend=step1.spend + step2.spend,
    )


def score_coarse_to_fine(client, items: Sequence[Item], taxonomy: Taxonomy, *, cache: ScoreCache | None = None, **kwargs) -> ScoreRun:
    """``score_coarse_to_fine_async`` for ordinary code."""
    return _run_cached(score_coarse_to_fine_async, cache, client, items, taxonomy, cache=cache, **kwargs)


def score_hybrid(client, items: Sequence[Item], taxonomy: Taxonomy, *, cache: ScoreCache | None = None, **kwargs) -> ScoreRun:
    """``score_hybrid_async`` for ordinary code."""
    return _run_cached(score_hybrid_async, cache, client, items, taxonomy, cache=cache, **kwargs)


def score_items(client, items: Sequence[Item], taxonomy: Taxonomy, *, cache: ScoreCache | None = None, **kwargs) -> ScoreRun:
    """``score_items_async`` for ordinary code."""
    return _run_cached(score_items_async, cache, client, items, taxonomy, cache=cache, **kwargs)


def estimate_items(client, items: Sequence[Item], taxonomy: Taxonomy, *, cache: ScoreCache | None = None, **kwargs) -> Spend:
    """``estimate_items_async`` for ordinary code."""
    return _run_cached(estimate_items_async, cache, client, items, taxonomy, cache=cache, **kwargs)
