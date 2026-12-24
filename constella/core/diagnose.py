"""What the counts say about a finished assignment, with no model call."""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Mapping
from itertools import combinations

from constella.core.models import Assignment
from constella.core.taxonomy import Taxonomy

BROAD_SHARE = 0.25  # a category holding more than this share of all items is too broad
OVERLAP_SHARE = 0.5  # two categories sharing more than this share of the smaller one are merge candidates
MIN_OVERLAP_ITEMS = 3  # below this a shared item or two is noise
DISPOSITIONS = ("placed", "facet_only", "unplaced", "unscored", "skipped")


def tree_hints(assignments: Mapping[str, Assignment], taxonomy: Taxonomy) -> dict:
    """What to look at in the tree:

    empty    categories that may hold items and hold none
    broad    (category, share of all items) above BROAD_SHARE
    overlap  (category a, category b, shared items, share of the smaller) above OVERLAP_SHARE;
             a category and its own ancestor are not compared
    sizes    items placed directly on each category
    """
    tree = taxonomy.tree
    members: dict[str, set] = {c.stable_id: set() for c in tree.categories}
    for item_id, a in assignments.items():
        for sid in a.category_ids():
            members.setdefault(sid, set()).add(item_id)
    total = len(assignments) or 1
    overlap = []
    for a, b in combinations(sorted(s for s, m in members.items() if m), 2):
        if a in tree.ancestors_of(b) or b in tree.ancestors_of(a):
            continue
        shared, smaller = len(members[a] & members[b]), min(len(members[a]), len(members[b]))
        if shared >= MIN_OVERLAP_ITEMS and shared / smaller > OVERLAP_SHARE:
            overlap.append((a, b, shared, round(shared / smaller, 2)))
    return {
        "empty": [c.stable_id for c in tree.categories if c.scorable and not members[c.stable_id]],
        "broad": [(sid, round(len(m) / total, 2)) for sid, m in members.items() if len(m) / total > BROAD_SHARE],
        "overlap": overlap,
        "sizes": {sid: len(m) for sid, m in members.items()},
    }


def diagnose(assignments: Mapping[str, Assignment], taxonomy: Taxonomy) -> dict:
    """Counts by outcome, source and facet value, the categories that most often just miss, and ``tree_hints``."""
    values = Counter({sid: 0 for sid in taxonomy.values})
    values.update(m.facet_value_stable_id for a in assignments.values() for ms in a.facets.values() for m in ms)
    found = Counter(a.derived_disposition for a in assignments.values())
    # near misses matter where nothing was accepted: they say which category is described too narrowly
    near = Counter(a.near_misses[0][0] for a in assignments.values() if a.near_misses and not a.categories)
    return {
        "items": len(assignments),
        "dispositions": {d: found[d] for d in DISPOSITIONS},
        "doubtful": sum(bool(a.doubtful_criterion_keys) for a in assignments.values()),
        "multi_category": sum(len(a.categories) > 1 for a in assignments.values()),
        "sources": dict(Counter(m.source for a in assignments.values() for m in a.categories)),
        "near_misses": sorted(near.items(), key=lambda x: (-x[1], x[0])),
        "facet_values": dict(values),
        "hints": tree_hints(assignments, taxonomy),
    }


def audit_sample(assignments: Mapping[str, Assignment], per_category: int = 5, seed: int = 0) -> dict[str, list[str]]:
    """Up to ``per_category`` items from each category to check by eye: {category: [item id, ...]}.

    Sampling per category keeps small ones from being missed. Human pins are left out: they need no check.
    """
    members: dict[str, list[str]] = {}
    for item_id, a in assignments.items():
        for m in a.categories:
            if m.source != "human":
                members.setdefault(m.category_stable_id, []).append(item_id)
    rng = random.Random(seed)
    return {sid: sorted(rng.sample(sorted(ids), min(per_category, len(ids)))) for sid, ids in sorted(members.items())}
