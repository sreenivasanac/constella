"""Ways to look at a set of items before naming anything: cards per group, distinctive terms, search, counts, duplicates.

Items marked sensitive are counted, but none of their text or metadata is ever returned.
"""

from __future__ import annotations

import re
import warnings
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from constella.core.groups import Group, nearest_groups, normalise
from constella.core.models import Criterion, Item
from constella.core.text import scoring_text

CHARS_PER_TOKEN = 4
CARDS_MAX_TOKENS = 4000
LINE_CHARS = 150  # of an item's text on its one-line sample
MAX_TERMS = 8
MAX_VOCABULARY = 50_000
SNIPPET_CHARS = 80  # on each side of a match
NEAR_DUPLICATE = 0.97  # cosine similarity; 56 pairs in the real 7,988-item corpus
BLOCK_ROWS = 2048  # rows compared at once: about 500 MB at 30,000 items instead of 3.6 GB for the full matrix
MAX_DUPLICATES = 10_000

URL = re.compile(r"https?://\S+|www\.\S+")
WORD = r"(?u)\b[^\W\d_][\w'-]+\b"  # starts with a letter, so counts and ids are not terms


def _flat(text: str) -> str:
    return " ".join(text.split())


def _by_id(items: Sequence[Item]) -> dict[str, Item]:
    return {i.id: i for i in items}


def _meta_values(item: Item, by: str) -> list[str]:
    value = item.entity_key if by == "entity_key" else item.meta.get(by)
    values = value if isinstance(value, (list, tuple, set)) else [value]
    return [str(v) for v in values if v not in (None, "")]


# --- terms ----------------------------------------------------------------------------------


def terms(items: Sequence[Item], groups: Sequence[Group], n: int = MAX_TERMS) -> dict[int, list[str]]:
    """The words and word pairs that set each group apart from the others (class-based TF-IDF, weighted by lift): {group id: [term, ...]}."""
    from scipy.sparse import csr_matrix
    from sklearn.feature_extraction.text import CountVectorizer

    by_id = _by_id(items)
    texts, owner = [], []
    for row, g in enumerate(groups):
        for item_id in g.ids:
            item = by_id[item_id]
            if not item.sensitive:
                texts.append(URL.sub(" ", scoring_text(item)))
                owner.append(row)
    try:
        vectorizer = CountVectorizer(stop_words="english", ngram_range=(1, 2), token_pattern=WORD, max_features=MAX_VOCABULARY)
        counts = vectorizer.fit_transform(texts)
    except ValueError:  # no text, or nothing but stop words
        return {g.id: [] for g in groups}
    names = vectorizer.get_feature_names_out()
    member = csr_matrix((np.ones(len(owner)), (owner, range(len(owner)))), shape=(len(groups), len(owner)))
    by_group = np.asarray((member @ counts).todense())  # groups x vocabulary; there are at most a few hundred groups
    share = by_group / np.maximum(by_group.sum(axis=1, keepdims=True), 1)
    overall = by_group.sum(axis=0) / by_group.sum()
    # frequency in the group times the log of its lift over the whole set: a word every group uses scores 0,
    # where the usual log(1 + mean / frequency) would still rank it high when there are few groups
    weight = share * np.log(np.maximum(share / overall, 1e-9)) if len(groups) > 1 else share
    out = {}
    for g, row in zip(groups, weight):
        picked: list[str] = []
        for j in np.argsort(-row, kind="stable"):
            if len(picked) == n or row[j] <= 0:
                break
            words = set(names[j].split())
            if not any(words <= set(p.split()) or set(p.split()) <= words for p in picked):  # "index bloat" already says "index"
                picked.append(str(names[j]))
        out[g.id] = picked
    return out


# --- cards ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Sample:
    id: str
    line: str  # "[author|domain] first 150 characters"


@dataclass(frozen=True)
class GroupCard:
    """Everything a person or an LLM needs to say what a group is about, without reading its members."""

    id: int
    size: int
    cohesion: float
    terms: list[str]
    top_meta: dict[str, list[tuple[str, int]]]
    nearest: list[tuple[int, float]]
    closest_category: tuple[str, float] | None
    typical: list[Sample] = field(default_factory=list)  # nearest the centre
    edge: list[Sample] = field(default_factory=list)  # far from the centre and from each other


def sample_line(item: Item, fields: Sequence[str] = (), chars: int = LINE_CHARS) -> str:
    if item.sensitive:
        return "(sensitive item, text withheld)"
    tags = "|".join(v for f in fields for v in _meta_values(item, f)[:1])
    text = _flat(scoring_text(item))[:chars]
    return f"[{tags}] {text}" if tags else text


def cards(
    items: Sequence[Item],
    groups: Sequence[Group],
    *,
    fields: Sequence[str] = (),
    criteria: Sequence[Criterion] = (),
    criterion_vectors: np.ndarray | None = None,
    n_typical: int = 3,
    n_edge: int = 2,
    n_terms: int = MAX_TERMS,
    n_top: int = 3,
) -> list[GroupCard]:
    """One card per group.

    ``fields`` names the metadata to count and to put in front of each sample line, e.g. ("author", "domain").
    With ``criteria`` and their vectors each card also names the category nearest to the group's centre.
    ``n_typical`` and ``n_edge`` cannot exceed what ``group()`` was asked to keep.
    """
    by_id, near, words = _by_id(items), nearest_groups(list(groups)), terms(items, groups, n_terms)
    categories = [(r, c) for r, c in enumerate(criteria) if c.kind == "category"]
    centres = normalise(criterion_vectors[[r for r, _ in categories]]) if categories and criterion_vectors is not None else None
    out = []
    for g in groups:
        top = {}
        for name in fields:
            found = Counter(v for i in g.ids if not by_id[i].sensitive for v in _meta_values(by_id[i], name))
            if found:
                top[name] = found.most_common(n_top)
        closest = None
        if centres is not None:
            sims = centres @ g.centroid
            closest = (categories[int(np.argmax(sims))][1].path_or_slug, float(sims.max()))
        out.append(GroupCard(
            id=g.id, size=g.size, cohesion=g.cohesion, terms=words[g.id], top_meta=top, nearest=near[g.id], closest_category=closest,
            typical=[Sample(i, sample_line(by_id[i], fields)) for i in g.central[:n_typical]],
            edge=[Sample(i, sample_line(by_id[i], fields)) for i in g.spread[:n_edge]],
        ))
    return out


def _render_card(card: GroupCard, prefix: str, samples: int) -> str:
    head = f"g{prefix}{card.id}  n={card.size}  tight={card.cohesion:.2f}"
    if card.nearest:
        head += "  near=" + ",".join(f"g{prefix}{j}" for j, _ in card.nearest)
    if card.closest_category:
        head += f"  closest={card.closest_category[0]} ({card.closest_category[1]:.2f})"
    lines = [head]
    if card.terms:
        lines.append("  terms: " + ", ".join(card.terms))
    lines += [f"  {name}: " + ", ".join(f"{v} ({n})" for v, n in top) for name, top in card.top_meta.items()]
    # typical samples say what the group is, so edges are the first to go
    shown = [("typical", s) for s in card.typical] + [("edge", s) for s in card.edge]
    lines += [f"  {kind}: {s.line}" for kind, s in shown[:samples]]
    return "\n".join(lines)


def render_cards(cards: Sequence[GroupCard], max_tokens: int = CARDS_MAX_TOKENS, prefix: str = "") -> str:
    """The cards as text within a token budget. Samples are dropped first, then the smallest groups, and it says so."""
    total = sum(c.size for c in cards)
    head = f"{total} items in {len(cards)} groups (tight = mean similarity to the group's centre)"
    most = max((len(c.typical) + len(c.edge) for c in cards), default=0)
    tries = [(s, len(cards)) for s in range(most, -1, -1)] + [(0, n) for n in range(len(cards) - 1, -1, -1)]
    for samples, shown in tries:
        lines = [head, *(_render_card(c, prefix, samples) for c in cards[:shown])]
        if samples < most:
            lines.append(f"({most - samples} of {most} samples per group not shown)")
        if shown < len(cards):
            lines.append(f"({len(cards) - shown} smaller groups not shown)")
        text = "\n".join(lines)
        if len(text) <= max_tokens * CHARS_PER_TOKEN:
            break
    return text


# --- search ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Hit:
    id: str
    field: str  # "title", "text" or "evidence"
    snippet: str | None  # None for a sensitive item


def grep(items: Sequence[Item], pattern: str, *, regex: bool = False, ignore_case: bool = True, limit: int | None = None) -> list[Hit]:
    """Items containing ``pattern``, with the first match in context. The pattern is literal unless ``regex``;
    a regular expression from an untrusted source can be slow, so leave it off there."""
    find = re.compile(pattern if regex else re.escape(pattern), re.I if ignore_case else 0)
    hits = []
    for item in items:
        evidence = item.meta.get("evidence") or ()
        evidence = [evidence] if isinstance(evidence, str) else evidence
        for name, text in (("title", item.title or ""), ("text", item.text), ("evidence", "\n".join(map(str, (*evidence, item.meta.get("agent_note") or ""))))):
            m = find.search(text)
            if m:
                start, end = max(0, m.start() - SNIPPET_CHARS), min(len(text), m.start() + SNIPPET_CHARS)
                hits.append(Hit(item.id, name, None if item.sensitive else _flat(text[start:end])))
                break
        if limit and len(hits) >= limit:
            break
    return hits


def semantic(query_vector: np.ndarray, vectors: np.ndarray, ids: Sequence[str], k: int = 50) -> list[tuple[str, float]]:
    """The k items nearest to a query, as (id, cosine similarity). The caller embeds the query with the items' model."""
    if len(ids) != len(vectors):
        raise ValueError("ids and vectors must have the same length")
    sims = normalise(vectors) @ normalise(np.atleast_2d(query_vector))[0]
    return [(ids[i], float(sims[i])) for i in np.argsort(-sims, kind="stable")[:k]]


def similar(item_id: str, vectors: np.ndarray, ids: Sequence[str], k: int = 20) -> list[tuple[str, float]]:
    """The k items nearest to one that is already in the set, itself left out."""
    ids = list(ids)
    if item_id not in ids:
        raise ValueError(f"no item with id {item_id!r}")
    return [hit for hit in semantic(vectors[ids.index(item_id)], vectors, ids, k + 1) if hit[0] != item_id][:k]


def stats(items: Sequence[Item], by: str, top: int = 20) -> dict:
    """How the items spread over one metadata field (or "entity_key"). A list value counts once for each entry."""
    counts: Counter = Counter()
    missing = sensitive = 0
    for item in items:
        if item.sensitive:
            sensitive += 1
            continue
        values = set(_meta_values(item, by))
        missing += not values
        counts.update(values)
    ranked = sorted(counts.items(), key=lambda x: (-x[1], x[0]))
    return {"items": len(items), "distinct": len(counts), "missing": missing, "sensitive": sensitive, "top": ranked[:top]}


# --- duplicates -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Duplicates:
    ids: tuple[str, ...]
    reason: str  # "entity_key", "text" or "vector"
    similarity: float = 1.0


def near_dupes(
    items: Sequence[Item],
    vectors: np.ndarray | None = None,
    threshold: float = NEAR_DUPLICATE,
    block: int = BLOCK_ROWS,
    limit: int = MAX_DUPLICATES,
) -> list[Duplicates]:
    """Items that are probably the same thing: one set per shared ``entity_key``, one per identical text
    (case and spacing aside), then pairs of items whose vectors are at least ``threshold`` alike.

    Items already in a set count once in the vector comparison. At most ``limit`` pairs are returned, with a warning.
    """
    out, repeats = [], set()
    for reason, key_of in (("entity_key", lambda i: i.entity_key), ("text", lambda i: _flat(f"{i.title or ''} {i.text}").casefold())):
        sets: dict = {}
        for n, item in enumerate(items):
            key = key_of(item)
            if key:
                sets.setdefault(key, []).append(n)
        for rows in sets.values():
            if len(rows) > 1:
                out.append(Duplicates(tuple(items[r].id for r in rows), reason))
                repeats.update(rows[1:])
    if vectors is None:
        return out
    if len(vectors) != len(items):
        raise ValueError("items and vectors must have the same length")
    keep = np.array([n for n in range(len(items)) if n not in repeats], dtype=int)
    v = normalise(vectors)[keep]
    pairs = []
    for start in range(0, len(v), block):
        sims = v[start : start + block] @ v[start:].T  # only what comes after, so each pair is seen once
        rows, cols = np.nonzero(sims >= threshold)
        later = cols > rows
        pairs += [Duplicates((items[keep[start + r]].id, items[keep[start + c]].id), "vector", float(sims[r, c]))
                  for r, c in zip(rows[later][: limit + 1], cols[later][: limit + 1])]
        if len(pairs) > limit:
            warnings.warn(f"more than {limit} similar pairs; only the first {limit} are returned. Raise the threshold", stacklevel=2)
            pairs = pairs[:limit]
            break
    return out + pairs
