"""From scores, agent labels and human decisions to one assignment per item. Pure and free to run again.

What a person decided always stands. Everything else is a candidate that has to earn its place.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence, Set
from dataclasses import dataclass, replace

import numpy as np

from constella.core.groups import normalise
from constella.core.models import (
    NEW_CATEGORY_CHOICE_KEY,
    NONE_CHOICE_KEY,
    Assignment,
    CategoryMatch,
    CategoryRole,
    Criterion,
    FacetMatch,
    HumanDecision,
)
from constella.core.taxonomy import Taxonomy, current_decisions

SHORTLIST = 8  # the best label was among the 8 nearest by embedding for 96.6% of items (measured)
ACCEPT = 0.80  # about 97% of labels accepted here were right (measured on TypeSafe; other providers calibrate differently)
DOUBTFUL_BELOW = 0.90  # accepted answers under this were right 17 times in 20, so they are worth a spot check
UNHASHED = "unhashed"  # evaluated, but the caller did not say which text was read

SOURCE_RANK = {"human": 0, "agent": 1, "classifier": 2, "import": 3}
ROLE_RANK = {"primary": 0, "secondary": 1, "other": 2, None: 3}
ROLES: tuple[CategoryRole, ...] = ("primary", "secondary", "other")


@dataclass(frozen=True)
class _Candidate:
    target: str
    source: str
    confidence: float | None = None
    role: str | None = None  # what an agent or an import asked for

    @property
    def order(self):
        """Best first: source, then the role that was asked for, then score (no score counts as certain), then id."""
        return SOURCE_RANK[self.source], ROLE_RANK[self.role], -(math.inf if self.confidence is None else self.confidence), self.target


def shortlist(item_vectors: np.ndarray, label_vectors: np.ndarray, n: int = SHORTLIST) -> np.ndarray:
    """Indices of the n labels nearest each item (cosine), nearest first. Shape (items, min(n, labels))."""
    sims = normalise(item_vectors) @ normalise(label_vectors).T
    return np.argsort(-sims, axis=1, kind="stable")[:, :n]


def shortlist_criteria(
    ids: Sequence[str],
    item_vectors: np.ndarray,
    criteria: Sequence[Criterion],
    criterion_vectors: np.ndarray,
    n_categories: int | None = SHORTLIST,
    n_facet_values: int | None = None,
) -> dict[str, list[str]]:
    """The criteria worth asking about for each item: {item id: [stable id, ...]}. None means all of that kind.

    Categories and facet values are ranked apart, so a format such as "repo" never crowds out a topic.
    """
    if len(ids) != len(item_vectors) or len(criteria) != len(criterion_vectors):
        raise ValueError("ids and item vectors, and criteria and criterion vectors, must have the same length")
    out: dict[str, list[str]] = {i: [] for i in ids}
    for kind, n in (("category", n_categories), ("facet_value", n_facet_values)):
        rows = [r for r, c in enumerate(criteria) if c.kind == kind]
        if not rows:
            continue
        if n is None:
            nearest = np.tile(np.arange(len(rows)), (len(ids), 1))
        else:
            nearest = shortlist(item_vectors, criterion_vectors[rows], n)
        for item_id, picks in zip(ids, nearest):
            out[item_id] += [criteria[rows[p]].target_stable_id for p in picks]
    return out


@dataclass
class _Human:
    """One item's decisions, resolved: which pins hold, which nodes are closed, and any pinned state."""

    pins: list[HumanDecision]  # categories, in display order
    facet_pins: dict[str, HumanDecision]  # by facet value id
    rejected: set[str]
    blocked: set[str]  # whole branches
    state: str | None


def _human(decisions: Iterable[HumanDecision], taxonomy: Taxonomy) -> _Human:
    # a decision about a merged node is a decision about its survivor
    followed, position = [], {}
    for n, d in enumerate(decisions):
        target = d.target_stable_id
        if target is not None:
            live = taxonomy.resolve(target)
            if live is None:
                if d.decision == "pinned" and target not in taxonomy._redirects:
                    raise ValueError(f"item {d.item_id!r} is pinned to an unknown node {target!r}")
                continue  # about a deleted node: nothing left to pin to or to keep out of
            if live not in (taxonomy.tree.by_id if d.target_kind == "category" else taxonomy.values):
                raise ValueError(f"item {d.item_id!r} has a decision about {target!r}, which is not a {d.target_kind}")
            if live != target:
                d = replace(d, target_stable_id=live)
        followed.append(d)
        position[id(d)] = n
    latest = lambda d: (d.when, position[id(d)])  # noqa: E731
    current = list(current_decisions(followed).values())
    pins = [d for d in current if d.target_kind == "category" and d.decision == "pinned"]
    state = next((d for d in current if d.target_kind == "state"), None)
    if state:  # it ends the pins made before it, and a pin made after it ends the state
        pins = [d for d in pins if latest(d) > latest(state)]
        state = None if pins else state
    primaries = sorted((d for d in pins if d.role == "primary"), key=latest)[-1:]  # a newer primary replaces an older one
    rank = lambda d: 0 if d in primaries else 1 if d.role in ("primary", None) else 1 + ROLE_RANK[d.role]  # noqa: E731
    pins.sort(key=lambda d: (rank(d), d.target_stable_id))
    return _Human(
        pins=pins,
        facet_pins={d.target_stable_id: d for d in sorted(current, key=latest) if d.target_kind == "facet_value" and d.decision == "pinned"},
        rejected={d.target_stable_id for d in current if d.target_stable_id and d.decision != "pinned"},
        blocked={d.target_stable_id for d in current if d.target_kind == "category" and d.decision == "rejected_subtree"},
        state=state.pinned_state if state else None,
    )


_ABSTAIN_CHOICES = (NONE_CHOICE_KEY, NEW_CATEGORY_CHOICE_KEY)


def _category_candidates(row, proposals, choice, taxonomy: Taxonomy, human: _Human, accept: float) -> list[_Candidate]:
    """Categories that something other than a person puts forward, before suppression and the cap."""
    tree = taxonomy.tree
    found = [_Candidate(m.category_stable_id, m.source, m.confidence, m.role) for p in proposals for m in p.categories]
    if choice not in _ABSTAIN_CHOICES:
        found += [_Candidate(t, "classifier", p) for t, p in row.items() if t in tree.by_id and p >= accept]
        if choice is not None and choice not in row:  # a winner that came with a score had to reach the cut-off above
            found.append(_Candidate(choice, "classifier"))
    best: dict[str, _Candidate] = {}
    for c in sorted(found, key=lambda c: c.order):
        node = tree.by_id.get(c.target)
        if node and node.scorable and node.status != "rejected" and _open(c.target, taxonomy, human):
            best.setdefault(c.target, c)
    pinned = {d.target_stable_id for d in human.pins}
    return [c for c in best.values() if c.target not in pinned]


def _open(target: str, taxonomy: Taxonomy, human: _Human) -> bool:
    return target not in human.rejected and not human.blocked & {target, *taxonomy.tree.ancestors_of(target)}


def _place(human: _Human, candidates: list[_Candidate], cap: int | None, secondary_accept: float) -> list[CategoryMatch]:
    """Pins first, then candidates while there is room. The role follows the position."""
    pins = [_Candidate(d.target_stable_id, "human", None, d.role) for d in human.pins]
    room = math.inf if cap is None else max(0, cap - len(pins))
    # when every pin was made as a secondary, the primary place is still free for the best candidate
    primary_free = all(p.role in ("secondary", "other") for p in pins)
    lead, rest = [], []
    for c in candidates:
        if len(lead) + len(rest) >= room:
            break
        if primary_free and not lead:
            lead.append(c)
        elif c.source != "classifier" or c.confidence is None or c.confidence >= secondary_accept:
            rest.append(c)
    return [CategoryMatch(c.target, ROLES[min(n, 2)], c.confidence, c.source) for n, c in enumerate([*lead, *pins, *rest])]


def _facets(row, proposals, taxonomy: Taxonomy, human: _Human, cutoff, automatic: bool) -> dict[str, list[FacetMatch]]:
    found = [_Candidate(m.facet_value_stable_id, m.source, m.confidence) for p in proposals for ms in p.facets.values() for m in ms]
    found += [_Candidate(t, "classifier", p) for t, p in row.items() if t in taxonomy.values and p >= cutoff(taxonomy.values[t].facet_stable_id)]
    best: dict[str, _Candidate] = {}
    for c in sorted(found, key=lambda c: c.order) if automatic else ():
        value = taxonomy.values.get(c.target)
        if value and value.scorable and "rejected" not in (value.status, taxonomy.facet(value.facet_stable_id).status) and c.target not in human.rejected:
            best.setdefault(c.target, c)
    out = {}
    for f in taxonomy.facets:
        ids = {v.stable_id for v in f.values}
        pins = [_Candidate(t, "human") for t in human.facet_pins if t in ids]  # oldest first
        rest = [c for c in best.values() if c.target in ids and c.target not in human.facet_pins]
        kept = (pins[-1:] or rest[:1]) if f.selection == "single" else sorted(pins, key=lambda c: c.target) + rest
        if kept:
            out[f.slug] = [FacetMatch(f.stable_id, c.target, c.confidence, c.source) for c in kept]
    return out


def assign(
    scores: Mapping[str, Mapping[str, float]],
    taxonomy: Taxonomy,
    *,
    accept: float = ACCEPT,
    secondary_accept: float | None = None,
    max_categories: int | None = None,
    facet_accept: float | Mapping[str, float] = ACCEPT,
    doubtful_below: float = DOUBTFUL_BELOW,
    suppress_ancestors: bool = True,
    human_decisions: Sequence[HumanDecision] = (),
    agent_proposals: Sequence[Assignment] = (),
    choice_selections: Mapping[str, str] | None = None,
    classification_hashes: Mapping[str, str] | None = None,
    skipped_ids: Set[str] = frozenset(),
    top_near_misses: int = 3,
) -> dict[str, Assignment]:
    """Reconcile everything known about each item into its assignment.

    scores             {item id: {category or facet value id: probability}}, from yes/no answers or a Choice's options
    accept             cut-off for a category; ``secondary_accept`` (default: the same) applies from the second one on
    max_categories     default: the tree's own limit. Human pins are never dropped for it
    facet_accept       one cut-off, or {facet slug: cut-off}; a facet that is not named uses the default
    suppress_ancestors when an item matches a node and its ancestor, keep the deeper one; human pins are exempt
    agent_proposals    labels an agent (or an import) set directly; they need no score and are not human pins
    choice_selections  {item id: winning option}; ``__none__`` means "looked, and no category fits"
    classification_hashes  {item id: hash of the text that was scored}, stored as ``evaluated_hash``. When it is given,
                       an item missing from it was not read in full: it keeps what was accepted, but is never "unplaced"

    An item nobody scored comes back "unscored", which is not the same as scored and rejected ("unplaced").
    """
    choices, hashes = choice_selections or {}, classification_hashes or {}
    secondary = accept if secondary_accept is None else secondary_accept
    cap = taxonomy.tree.max_categories if max_categories is None else max_categories
    by_item_h: dict[str, list[HumanDecision]] = {}
    for d in human_decisions:
        by_item_h.setdefault(d.item_id, []).append(d)
    by_item_p: dict[str, list[Assignment]] = {}
    for p in agent_proposals:
        if any(m.source == "human" for m in (*p.categories, *(m for ms in p.facets.values() for m in ms))):
            raise ValueError("a proposal cannot claim to be human; pass a HumanDecision instead")
        by_item_p.setdefault(p.item_id, []).append(p)

    def facet_cutoff(facet_id: str) -> float:
        return facet_accept.get(taxonomy.facet(facet_id).slug, ACCEPT) if isinstance(facet_accept, Mapping) else facet_accept

    out = {}
    for item_id in dict.fromkeys((*scores, *choices, *by_item_h, *by_item_p, *sorted(skipped_ids))):
        row, choice, proposals = scores.get(item_id, {}), choices.get(item_id), by_item_p.get(item_id, [])
        if not all(0 <= p <= 1 for p in row.values()):
            raise ValueError(f"scores must be between 0 and 1; item {item_id!r} has one that is not")
        human = _human(by_item_h.get(item_id, ()), taxonomy)
        # an agent may set an item aside only where no person has said where it goes
        decided = human.pins or human.facet_pins or human.state
        skipped = item_id in skipped_ids or human.state == "skipped" or (any(p.skipped for p in proposals) and not decided)

        candidates = [] if skipped or human.state else _category_candidates(row, proposals, choice, taxonomy, human, accept)
        if suppress_ancestors:
            held = {c.target for c in candidates} | {d.target_stable_id for d in human.pins}
            above = {a for t in held for a in taxonomy.tree.ancestors_of(t)}
            candidates = [c for c in candidates if c.target not in above]
        categories = _place(human, candidates, cap, secondary)
        facets = _facets(row, proposals, taxonomy, human, facet_cutoff, automatic=not skipped)

        # given hashes, an item without one was not read in full: some question about it got no answer
        unlisted = UNHASHED if classification_hashes is None or human.state == "unplaced" else None
        evaluated = choice is not None or human.state == "unplaced" or any(t in taxonomy.tree.by_id for t in row)
        proposed_hash = next((p.evaluated_hash for p in proposals if p.evaluated_hash), None)
        under = [(t, p) for t, p in row.items() if p < accept and t in taxonomy.tree.by_id and _open(t, taxonomy, human)
                 and taxonomy.tree.by_id[t].scorable and taxonomy.tree.by_id[t].status != "rejected"]
        needs_new_category = choice == NEW_CATEGORY_CHOICE_KEY and not categories and not skipped and not human.state
        out[item_id] = Assignment(
            item_id=item_id,
            categories=categories,
            facets=facets,
            evaluated_hash=(hashes.get(item_id) or unlisted) if evaluated else proposed_hash,
            skipped=skipped,
            doubtful_criterion_keys=[
                *(f"cat:{taxonomy.path_or_slug(m.category_stable_id)}" for m in categories if _doubtful(m, doubtful_below)),
                *(f"facet:{taxonomy.path_or_slug(m.facet_value_stable_id)}" for ms in facets.values() for m in ms if _doubtful(m, doubtful_below)),
            ],
            near_misses=sorted(under, key=lambda x: (-x[1], x[0]))[:top_near_misses],
            needs_new_category=needs_new_category,
        )
    return out


def _doubtful(match: CategoryMatch | FacetMatch, below: float) -> bool:
    return match.source == "classifier" and match.confidence is not None and match.confidence < below
