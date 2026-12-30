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
    *,
    taxonomy: Taxonomy | None = None,
    max_per_root: int | None = None,
) -> dict[str, list[str]]:
    """The criteria worth asking about for each item: {item id: [stable id, ...]}. None means all of that kind.

    Categories and facet values are ranked apart, so a format such as "repo" never crowds out a topic.
    When ``max_per_root`` and ``taxonomy`` are supplied, category shortlists cap how many candidates come from the
    same root branch before backfilling from remaining ranked candidates (so deep branches don't crowd out secondary roots).
    """
    if len(ids) != len(item_vectors) or len(criteria) != len(criterion_vectors):
        raise ValueError("ids and item vectors, and criteria and criterion vectors, must have the same length")
    if max_per_root is not None and max_per_root < 1:
        raise ValueError("max_per_root must be at least 1")
    out: dict[str, list[str]] = {i: [] for i in ids}
    root_of: dict[str, str] = {}
    if taxonomy is not None and max_per_root is not None:
        for c in taxonomy.tree.categories:
            anc = taxonomy.tree.ancestors_of(c.stable_id)
            root_of[c.stable_id] = anc[-1] if anc else c.stable_id

    for kind, n in (("category", n_categories), ("facet_value", n_facet_values)):
        rows = [r for r, c in enumerate(criteria) if c.kind == kind]
        if not rows:
            continue
        if n is None:
            nearest = np.tile(np.arange(len(rows)), (len(ids), 1))
            for item_id, picks in zip(ids, nearest):
                out[item_id] += [criteria[rows[p]].target_stable_id for p in picks]
        elif kind == "category" and max_per_root is not None and taxonomy is not None:
            ranked = shortlist(item_vectors, criterion_vectors[rows], len(rows))
            for item_id, picks in zip(ids, ranked):
                chosen: list[str] = []
                overflow: list[str] = []
                per_root: dict[str, int] = {}
                for p in picks:
                    sid = criteria[rows[p]].target_stable_id
                    root = root_of.get(sid, sid)
                    if per_root.get(root, 0) < max_per_root:
                        chosen.append(sid)
                        per_root[root] = per_root.get(root, 0) + 1
                        if len(chosen) >= n:
                            break
                    else:
                        overflow.append(sid)
                if len(chosen) < n:
                    chosen.extend(overflow[: n - len(chosen)])
                out[item_id] += chosen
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


def _branch_mass_candidates(
    row: Mapping[str, float],
    taxonomy: Taxonomy,
    human: _Human,
    accept: float,
    existing_targets: set[str],
) -> list[_Candidate]:
    """Evaluate subtree probability mass before suppress_ancestors so probability split across parent + children
    (e.g. 0.35 + 0.30 + 0.30 = 0.95) does not drop a high-certainty item to unplaced."""
    tree = taxonomy.tree
    open_scores: dict[str, float] = {}
    for t, p in row.items():
        node = tree.by_id.get(t)
        if node and node.scorable and node.status != "rejected" and _open(t, taxonomy, human):
            open_scores[t] = p
    if not open_scores:
        return []

    # Accumulate probability mass upward to every ancestor (and self)
    subtree_mass: dict[str, float] = {}
    subtree_members: dict[str, list[tuple[str, float]]] = {}
    for t, p in open_scores.items():
        for anc in (t, *tree.ancestors_of(t)):
            subtree_mass[anc] = subtree_mass.get(anc, 0.0) + p
            subtree_members.setdefault(anc, []).append((t, p))

    # Find deepest branches whose total mass >= accept and that don't already have an accepted node
    promoted: dict[str, _Candidate] = {}
    # Sort deepest first so specific sub-branches win over root
    nodes_by_depth = sorted(subtree_mass, key=lambda sid: (-len(tree.ancestors_of(sid)), -subtree_mass[sid], sid))
    covered_ancestors: set[str] = set()
    for branch_id in nodes_by_depth:
        mass = subtree_mass[branch_id]
        if mass < accept or branch_id in covered_ancestors:
            continue
        members = subtree_members[branch_id]
        if any(m in existing_targets for m, _ in members):
            covered_ancestors.update(tree.ancestors_of(branch_id))
            continue
        # Only promote when mass actually comes from multiple nodes in the branch
        if len(members) < 2:
            continue
        best_target, _ = max(members, key=lambda x: (x[1], len(tree.ancestors_of(x[0])), x[0]))
        promoted.setdefault(best_target, _Candidate(best_target, "classifier", min(1.0, mass)))
        covered_ancestors.add(branch_id)
        covered_ancestors.update(tree.ancestors_of(branch_id))
    return list(promoted.values())


def _category_candidates(
    row,
    proposals,
    choice,
    taxonomy: Taxonomy,
    human: _Human,
    accept: float,
    *,
    secondary_accept: float | None = None,
    branch_mass_rollup: bool = False,
) -> list[_Candidate]:
    """Categories that something other than a person puts forward, before suppression and the cap."""
    tree = taxonomy.tree
    found = [_Candidate(m.category_stable_id, m.source, m.confidence, m.role) for p in proposals for m in p.categories]
    if choice not in _ABSTAIN_CHOICES:
        # In choice mode, secondary_accept may be lower than primary accept (softmax sums to 1.0).
        min_floor = min(accept, secondary_accept) if secondary_accept is not None else accept
        found += [_Candidate(t, "classifier", p) for t, p in row.items() if t in tree.by_id and p >= min_floor]
        # Only treat an unscored choice winner as accepted when the provider omitted probabilities entirely.
        if choice is not None and not row:
            found.append(_Candidate(choice, "classifier"))
    best: dict[str, _Candidate] = {}
    for c in sorted(found, key=lambda c: c.order):
        node = tree.by_id.get(c.target)
        if node and node.scorable and node.status != "rejected" and _open(c.target, taxonomy, human):
            best.setdefault(c.target, c)
    if branch_mass_rollup and choice not in _ABSTAIN_CHOICES:
        above_primary = {t for t, c in best.items() if c.source != "classifier" or c.confidence is None or c.confidence >= accept}
        for rolled in _branch_mass_candidates(row, taxonomy, human, accept, above_primary):
            existing = best.get(rolled.target)
            if existing is None or (existing.source == "classifier" and (existing.confidence or 0.0) < (rolled.confidence or 0.0)):
                best[rolled.target] = rolled
    pinned = {d.target_stable_id for d in human.pins}
    return [c for c in sorted(best.values(), key=lambda c: c.order) if c.target not in pinned]


def _open(target: str, taxonomy: Taxonomy, human: _Human) -> bool:
    return target not in human.rejected and not human.blocked & {target, *taxonomy.tree.ancestors_of(target)}


def _place(
    human: _Human,
    candidates: list[_Candidate],
    cap: int | None,
    accept: float,
    secondary_accept: float,
) -> list[CategoryMatch]:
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
            if c.source != "classifier" or c.confidence is None or c.confidence >= accept:
                lead.append(c)
        elif (not primary_free or lead) and (c.source != "classifier" or c.confidence is None or c.confidence >= secondary_accept):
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
    branch_mass_rollup: bool | None = None,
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

        item_branch_mass = (choice is not None) if branch_mass_rollup is None else branch_mass_rollup
        candidates = (
            []
            if skipped or human.state
            else _category_candidates(
                row,
                proposals,
                choice,
                taxonomy,
                human,
                accept,
                secondary_accept=secondary,
                branch_mass_rollup=item_branch_mass,
            )
        )
        if suppress_ancestors:
            primary_free = all(p.role in ("secondary", "other") for p in human.pins)
            # Only primary-eligible descendants (or any descendant when a human pin already fills primary) suppress ancestors,
            # so a secondary-only child never wipes out a valid primary parent.
            suppressors = {
                c.target
                for c in candidates
                if not primary_free or c.source != "classifier" or c.confidence is None or c.confidence >= accept
            } | {d.target_stable_id for d in human.pins}
            above = {a for t in suppressors for a in taxonomy.tree.ancestors_of(t)}
            candidates = [c for c in candidates if c.target not in above]
        categories = _place(human, candidates, cap, accept, secondary)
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
