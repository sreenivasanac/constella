"""Warnings about descriptions a scorer is likely to misread. They never block an edit.

The style: one head concept, stated as fact, plus "for example ...". A scorer reads a description literally,
so a hedge or an exclusion inside it pulls answers the wrong way.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from constella.core.models import Category, Facet
from constella.core.taxonomy import Taxonomy

MAX_DESCRIPTION_CHARS = 200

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


def lint(taxonomy: Taxonomy) -> list[LintWarning]:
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
    return out
