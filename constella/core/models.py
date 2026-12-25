"""The domain model: items, one category tree, flat facets, human decisions and assignments.

Everything here is a plain value. Nodes are found by ``stable_id``, which survives renames and moves; paths
such as ``AI/Agents/MCP`` are always derived from the tree.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import cached_property
from typing import Any, Literal

SelectionMode = Literal["single", "multi"]
CategoryRole = Literal["primary", "secondary", "other"]
AssignSource = Literal["human", "agent", "classifier", "import"]
NodeStatus = Literal["proposed", "approved", "rejected"]
HumanDecisionKind = Literal["pinned", "rejected", "rejected_subtree"]
# "unplaced" and "unscored" together are what a UI shows as "Uncategorized".
DerivedDisposition = Literal["placed", "facet_only", "unplaced", "unscored", "skipped"]

PATH_SEP = "/"
NONE_CHOICE_KEY = "__none__"  # the abstention option of a Choice question
NONE_CHOICE_DESC = "Unclear, low-substance, or off-topic item that does not belong in any category."  # not "above": Gemini reorders the options
NEW_CATEGORY_CHOICE_KEY = "__new_category__"  # substantive item that fits no existing category well
NEW_CATEGORY_CHOICE_DESC = "Substantive item on a clear topic or goal that does not fit any other option well and may need a new category or subfolder."
MAX_CHOICE_OPTIONS = 255  # every provider's limit, abstention included


@dataclass(frozen=True)
class Item:
    """One thing being organised. ``text`` is what the source said; evidence added later lives in ``meta``
    (keys ``evidence`` and ``agent_note``) and joins the text only when it is sent (see ``scoring_text``)."""

    id: str
    text: str
    title: str | None = None
    entity_key: str | None = None  # groups items that are the same thing, e.g. a canonical video id
    embedding_hash: str | None = None
    classification_hash: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    sensitive: bool = False  # never sent to a cloud service, and never shown in cards, terms or snippets


# --- classification scheme ------------------------------------------------------------------


@dataclass(frozen=True)
class Category:
    stable_id: str
    name: str
    description: str  # one factual line; the scorer reads it literally
    parent_stable_id: str | None = None
    scorable: bool = True  # False makes it a pure container
    status: NodeStatus = "approved"
    origin: AssignSource = "agent"
    sort: int = 0
    color: str | None = None


@dataclass(frozen=True)
class FacetValue:
    stable_id: str
    facet_stable_id: str
    slug: str
    name: str
    description: str
    scorable: bool = True
    status: NodeStatus = "approved"
    origin: AssignSource = "agent"
    sort: int = 0


@dataclass(frozen=True)
class Facet:
    stable_id: str
    slug: str
    name: str
    description: str
    selection: SelectionMode = "multi"  # "single": at most one value per item
    status: NodeStatus = "approved"
    sort: int = 0
    color: str | None = None
    values: tuple[FacetValue, ...] = ()


def _check_text(kind: str, name: str, description: str) -> None:
    if not name.strip():
        raise ValueError(f"a {kind} needs a name")
    if not description.strip() or "\n" in description.strip():
        raise ValueError(f"{kind} {name!r} needs a description of exactly one line")


@dataclass(frozen=True)
class CategoryTree:
    """Categories with at most one parent each. A tree that breaks a rule cannot be built."""

    categories: tuple[Category, ...] = ()
    max_categories: int | None = 1  # per item; None for no limit

    def __post_init__(self):
        object.__setattr__(self, "categories", tuple(self.categories))
        if self.max_categories is not None and self.max_categories < 1:
            raise ValueError("max_categories must be at least 1, or None for no limit")
        if len(self.by_id) != len(self.categories):
            raise ValueError("category ids must be unique")
        siblings = set()
        for c in self.categories:
            _check_text("category", c.name, c.description)
            if PATH_SEP in c.name:
                raise ValueError(f"category name {c.name!r} may not contain {PATH_SEP!r}")
            if c.parent_stable_id is not None and c.parent_stable_id not in self.by_id:
                raise ValueError(f"category {c.name!r} has an unknown parent {c.parent_stable_id!r}")
            key = (c.parent_stable_id, c.name.casefold())
            if key in siblings:
                raise ValueError(f"two categories named {c.name!r} share a parent")
            siblings.add(key)
        self._ancestors  # noqa: B018  (computing it is the cycle check)

    @cached_property
    def by_id(self) -> dict[str, Category]:
        return {c.stable_id: c for c in self.categories}

    @cached_property
    def _ancestors(self) -> dict[str, tuple[str, ...]]:
        """For each category, its ancestors from the parent up to the root."""
        out: dict[str, tuple[str, ...]] = {}
        for c in self.categories:
            chain, parent = [], c.parent_stable_id
            while parent is not None:
                if parent == c.stable_id or parent in chain:
                    raise ValueError(f"category {c.name!r} is its own ancestor")
                chain.append(parent)
                parent = self.by_id[parent].parent_stable_id
            out[c.stable_id] = tuple(chain)
        return out

    def ancestors_of(self, stable_id: str) -> tuple[str, ...]:
        return self._ancestors[stable_id]

    def children_of(self, stable_id: str | None) -> list[Category]:
        return [c for c in self.categories if c.parent_stable_id == stable_id]

    @cached_property
    def _paths(self) -> dict[str, str]:
        return {sid: PATH_SEP.join(self.by_id[a].name for a in (*reversed(up), sid)) for sid, up in self._ancestors.items()}

    def path_of(self, stable_id: str) -> str:
        """The slash path, e.g. ``AI/Agents/MCP``."""
        return self._paths[stable_id]


@dataclass(frozen=True)
class RetiredNode:
    """A deleted or merged node. Its id is never used again, so a rejected idea cannot quietly return."""

    stable_id: str
    path: str
    redirect_stable_id: str | None = None


@dataclass(frozen=True)
class Criterion:
    """One thing a scorer can be asked about. Categories and facet values meet only here."""

    kind: Literal["category", "facet_value"]
    target_stable_id: str
    facet_stable_id: str | None
    key: str  # "cat:AI/Agents/MCP" or "facet:action/unsubscribe"
    path_or_slug: str
    description: str


# --- durable human decisions ----------------------------------------------------------------


@dataclass(frozen=True)
class HumanDecision:
    """What a person decided about one item. Outlives every scoring run."""

    item_id: str
    target_kind: Literal["category", "facet_value", "state"]
    target_stable_id: str | None
    facet_stable_id: str | None = None
    decision: HumanDecisionKind = "pinned"
    role: CategoryRole | None = None
    pinned_state: Literal["unplaced", "skipped"] | None = None
    updated_at: str | None = None  # ISO 8601; a time without a zone is read as UTC

    def __post_init__(self):
        if self.target_kind == "state":
            if self.target_stable_id is not None or self.pinned_state is None or self.decision != "pinned":
                raise ValueError("a state decision pins 'unplaced' or 'skipped' and has no target")
        elif self.target_stable_id is None or self.pinned_state is not None:
            raise ValueError("a category or facet decision needs a target and has no pinned_state")
        if self.role is not None and (self.target_kind != "category" or self.decision != "pinned"):
            raise ValueError("only a pinned category has a role")
        self.when  # noqa: B018  (rejects an unreadable time here, not in the middle of a run)

    @cached_property
    def when(self) -> datetime:
        """The time to order decisions by; one without a time is older than any that has one."""
        if self.updated_at is None:
            return datetime.min.replace(tzinfo=timezone.utc)
        at = datetime.fromisoformat(self.updated_at)
        return at if at.tzinfo else at.replace(tzinfo=timezone.utc)


# --- assignments ----------------------------------------------------------------------------


@dataclass(frozen=True)
class CategoryMatch:
    category_stable_id: str
    role: CategoryRole
    confidence: float | None = None
    source: AssignSource = "classifier"


@dataclass(frozen=True)
class FacetMatch:
    facet_stable_id: str
    facet_value_stable_id: str
    confidence: float | None = None
    source: AssignSource = "classifier"


@dataclass
class Assignment:
    item_id: str
    categories: list[CategoryMatch] = field(default_factory=list)
    facets: dict[str, list[FacetMatch]] = field(default_factory=dict)  # by facet slug
    evaluated_hash: str | None = None  # the text that was scored; None when it never was
    skipped: bool = False
    doubtful_criterion_keys: list[str] = field(default_factory=list)  # accepted, but worth a spot check
    near_misses: list[tuple[str, float]] = field(default_factory=list)  # best categories under the cut-off
    needs_new_category: bool = False  # substantive item that fit no listed category and may need a new one

    @property
    def derived_disposition(self) -> DerivedDisposition:
        if self.skipped:
            return "skipped"
        if self.categories:
            return "placed"
        if any(self.facets.values()):
            return "facet_only"
        return "unplaced" if self.evaluated_hash else "unscored"

    def category_ids(self) -> Iterator[str]:
        return (m.category_stable_id for m in self.categories)
