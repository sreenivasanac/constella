"""Warnings about descriptions a scorer is likely to misread. They never block an edit.

The style: one head concept, stated as fact, plus "for example ...". A scorer reads a description literally,
so a hedge or an exclusion inside it pulls answers the wrong way.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from constella.core.groups import normalise
from constella.core.models import Category, Facet
from constella.core.taxonomy import Taxonomy

MAX_DESCRIPTION_CHARS = 200
OVERLAP_THRESHOLD = 0.85  # advisory cosine-similarity warning for overlapping category descriptions

HEDGE = re.compile(r"\b(mainly|mostly|primarily)\b", re.I)
NEGATION = re.compile(r"\b(not|except|excluding)\b", re.I)
# factual wording found 72% of the right items, "useful for ..." wording 24% (measured)
HYPOTHETICAL = re.compile(r"\b(useful (for|as|to)|could be|might be|may be|would be)\b", re.I)
EXAMPLE = re.compile(r"\b(for example|for instance|such as|e\.g\.)", re.I)


@dataclass(frozen=True)
class LintWarning:
    stable_id: str
    path_or_slug: str
    rule: str
    message: str


def lint_overlap(
    taxonomy: Taxonomy,
    category_vectors: Mapping[str, np.ndarray] | np.ndarray,
    *,
    threshold: float = OVERLAP_THRESHOLD,
) -> list[LintWarning]:
    """Advisory lint warning for pairs of categories whose description embeddings have cosine similarity >= threshold.

    ``category_vectors`` may be a mapping ``{stable_id: vector}`` or a 2-D array aligned with
    ``taxonomy.to_criteria("categories")`` (or ``taxonomy.tree.categories`` if the lengths match).
    """
    if isinstance(category_vectors, Mapping):
        cats = [c for c in taxonomy.tree.categories if c.stable_id in category_vectors and c.status != "rejected"]
        if len(cats) < 2:
            return []
        vecs = normalise(np.stack([np.asarray(category_vectors[c.stable_id], dtype=np.float32) for c in cats]))
    else:
        arr = np.asarray(category_vectors, dtype=np.float32)
        if arr.ndim != 2 or len(arr) < 2:
            return []
        scorable_cats = [c for c in taxonomy.tree.categories if c.scorable and c.status != "rejected"]
        if len(arr) == len(scorable_cats):
            cats = scorable_cats
        elif len(arr) == len(taxonomy.tree.categories):
            cats = list(taxonomy.tree.categories)
        else:
            raise ValueError(
                f"category_vectors has {len(arr)} rows; expected {len(scorable_cats)} (scorable categories) or {len(taxonomy.tree.categories)} (all categories)"
            )
        vecs = normalise(arr)

    sims = vecs @ vecs.T
    out: list[LintWarning] = []
    for i in range(len(cats)):
        for j in range(i + 1, len(cats)):
            sim = float(sims[i, j])
            if sim >= threshold:
                path_i = taxonomy.path_or_slug(cats[i].stable_id)
                path_j = taxonomy.path_or_slug(cats[j].stable_id)
                out.append(
                    LintWarning(
                        cats[i].stable_id,
                        path_i,
                        "high_overlap",
                        f"description cosine similarity {sim:.2f} >= {threshold:.2f} with {path_j!r}",
                    )
                )
    return out


def lint(
    taxonomy: Taxonomy,
    *,
    category_vectors: Mapping[str, np.ndarray] | np.ndarray | None = None,
    overlap_threshold: float = OVERLAP_THRESHOLD,
) -> list[LintWarning]:
    out = []
    seen: dict = {}
    nodes = [*taxonomy.tree.categories, *taxonomy.facets, *taxonomy.values.values()]
    for node in nodes:
        text = node.description

        def warn(rule, message):
            out.append(LintWarning(node.stable_id, taxonomy.path_or_slug(node.stable_id), rule, message))

        if HEDGE.search(text):
            warn("hedge", "drop 'mainly', 'mostly' or 'primarily' and name the one subject")
        if NEGATION.search(text):
            warn("negation", "say what belongs here; an exclusion makes the scorer think of the excluded thing")
        if HYPOTHETICAL.search(text):
            warn("hypothetical", "state what the item is or shows, not what it could be used for")
        if not isinstance(node, Facet) and not EXAMPLE.search(text):
            warn("no_example", "add 'for example ...' with one or two concrete cases")
        if len(text) > MAX_DESCRIPTION_CHARS:
            warn("too_long", f"keep it under {MAX_DESCRIPTION_CHARS} characters")
        group = node.parent_stable_id if isinstance(node, Category) else getattr(node, "facet_stable_id", "facets")
        key = (type(node), group, " ".join(text.casefold().split()))
        if key in seen:
            warn("same_as_sibling", f"has the same description as {seen[key]!r}")
        seen.setdefault(key, taxonomy.path_or_slug(node.stable_id))
    if category_vectors is not None:
        out.extend(lint_overlap(taxonomy, category_vectors, threshold=overlap_threshold))
    return out
