"""The taxonomy: one category tree plus flat facets, edited by returning a new value.

Edits that can touch what a person decided (``merge`` and ``delete``) take the human decisions and hand them
back updated, together with any that now contradict each other.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from functools import cached_property

from constella.core.models import (
    MAX_CHOICE_OPTIONS,
    NEW_CATEGORY_CHOICE_DESC,
    NEW_CATEGORY_CHOICE_KEY,
    NONE_CHOICE_DESC,
    NONE_CHOICE_KEY,
    PATH_SEP,
    Category,
    CategoryTree,
    Criterion,
    Facet,
    FacetValue,
    HumanDecision,
    RetiredNode,
    _check_text,
)

Node = Category | Facet | FacetValue
SCOPES = ("scorable", "categories", "facets", "all")


@dataclass(frozen=True)
class DecisionConflict:
    """Decisions that can no longer all hold after an edit. The most recent one stays in force until a person chooses."""

    item_id: str
    target_stable_id: str  # the surviving node, or the single-select facet
    decisions: tuple[HumanDecision, ...]


@dataclass(frozen=True)
class TaxonomyEdit:
    taxonomy: Taxonomy
    human_decisions: tuple[HumanDecision, ...]
    conflicts: tuple[DecisionConflict, ...] = ()


def current_decisions(decisions: Iterable[HumanDecision]) -> dict[tuple[str, str, str | None], HumanDecision]:
    """The decision in force for each (item, target kind, target): the latest one; on a tie, the later entry."""
    out: dict = {}
    for d in decisions:
        key = (d.item_id, d.target_kind, d.target_stable_id)
        if key not in out or d.when >= out[key].when:
            out[key] = d
    return out


@dataclass(frozen=True)
class Taxonomy:
    tree: CategoryTree = CategoryTree()
    facets: tuple[Facet, ...] = ()
    retired: tuple[RetiredNode, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "facets", tuple(self.facets))
        object.__setattr__(self, "retired", tuple(self.retired))
        slugs = [f.slug for f in self.facets]
        if len(set(slugs)) != len(slugs):
            raise ValueError("facet slugs must be unique")
        for f in self.facets:
            _check_text("facet", f.name, f.description)
            value_slugs = [v.slug for v in f.values]
            if len(set(value_slugs)) != len(value_slugs):
                raise ValueError(f"facet {f.slug!r} has two values with one slug")
            for v in f.values:
                _check_text("facet value", v.name, v.description)
                if v.facet_stable_id != f.stable_id:
                    raise ValueError(f"facet value {v.slug!r} names another facet as its own")
            if any(not s or PATH_SEP in s for s in (f.slug, *value_slugs)):
                raise ValueError(f"facet {f.slug!r} has an empty slug or one containing {PATH_SEP!r}")
        live = [c.stable_id for c in self.tree.categories] + [f.stable_id for f in self.facets] + list(self.values)
        if len(set(live)) != len(self.tree.categories) + len(self.facets) + sum(len(f.values) for f in self.facets):
            raise ValueError("ids must be unique across categories, facets and facet values")
        back = set(live) & {r.stable_id for r in self.retired}
        if back:
            raise ValueError(f"retired ids cannot be used again: {', '.join(sorted(back))}")

    # --- lookups ---

    @cached_property
    def values(self) -> dict[str, FacetValue]:
        return {v.stable_id: v for f in self.facets for v in f.values}

    @cached_property
    def _facets_by_id(self) -> dict[str, Facet]:
        return {f.stable_id: f for f in self.facets}

    def facet(self, stable_id: str) -> Facet:
        return self._facets_by_id[stable_id]

    def node(self, stable_id: str) -> Node:
        for index in (self.tree.by_id, self._facets_by_id, self.values):
            if stable_id in index:
                return index[stable_id]
        raise KeyError(f"no category, facet or facet value with id {stable_id!r}")

    def path_or_slug(self, stable_id: str) -> str:
        node = self.node(stable_id)
        if isinstance(node, Category):
            return self.tree.path_of(stable_id)
        if isinstance(node, Facet):
            return node.slug
        return f"{self.facet(node.facet_stable_id).slug}{PATH_SEP}{node.slug}"

    @cached_property
    def _redirects(self) -> dict[str, str | None]:
        return {r.stable_id: r.redirect_stable_id for r in self.retired}

    def resolve(self, stable_id: str) -> str | None:
        """The live node an id stands for now, following merges. None when it is unknown or was deleted."""
        seen = set()
        while stable_id in self._redirects and stable_id not in seen:
            seen.add(stable_id)
            stable_id = self._redirects[stable_id]
        live = stable_id in self.tree.by_id or stable_id in self._facets_by_id or stable_id in self.values
        return stable_id if live else None

    # --- edits ---

    def _with(self, categories=None, facets=None, retired=()) -> Taxonomy:
        tree = self.tree if categories is None else replace(self.tree, categories=tuple(categories))
        return Taxonomy(tree, self.facets if facets is None else tuple(facets), (*self.retired, *retired))

    def _with_facet(self, facet: Facet) -> list[Facet]:
        return [facet if f.stable_id == facet.stable_id else f for f in self.facets]

    def _without_value(self, value: FacetValue) -> list[Facet]:
        owner = self.facet(value.facet_stable_id)
        return self._with_facet(replace(owner, values=tuple(v for v in owner.values if v is not value)))

    def add(self, *nodes: Node) -> Taxonomy:
        """Add categories, facets and facet values together; a child may come before its parent."""
        categories = list(self.tree.categories)
        facets = {f.stable_id: f for f in self.facets}
        for node in nodes:
            if isinstance(node, Category):
                categories.append(node)
            elif isinstance(node, Facet):
                if node.stable_id in facets:
                    raise ValueError(f"ids must be unique; {node.stable_id!r} is taken")
                facets[node.stable_id] = node
        for node in nodes:
            if isinstance(node, FacetValue):
                if node.facet_stable_id not in facets:
                    raise ValueError(f"facet value {node.slug!r} has an unknown facet {node.facet_stable_id!r}")
                owner = facets[node.facet_stable_id]
                facets[owner.stable_id] = replace(owner, values=(*owner.values, node))
        return self._with(categories, facets.values())

    def update(self, stable_id: str, /, **changes) -> Taxonomy:
        """Change a node's own fields: name, slug, description, scorable, status, selection, sort, color."""
        fixed = {"stable_id", "parent_stable_id", "facet_stable_id", "values"} & set(changes)
        if fixed:
            raise ValueError(f"update cannot change {', '.join(sorted(fixed))}; use add, move, merge or delete")
        return self._swap(replace(self.node(stable_id), **changes))

    def _swap(self, node: Node) -> Taxonomy:
        if isinstance(node, Category):
            return self._with(categories=[node if c.stable_id == node.stable_id else c for c in self.tree.categories])
        if isinstance(node, Facet):
            return self._with(facets=self._with_facet(node))
        owner = self.facet(node.facet_stable_id)
        return self._with(facets=self._with_facet(replace(owner, values=tuple(node if v.stable_id == node.stable_id else v for v in owner.values))))

    def move(self, stable_id: str, to: str | None) -> Taxonomy:
        """Put a category under another one (None: at the root), or a facet value in another facet. Ids do not change."""
        node = self.node(stable_id)
        if isinstance(node, Category):
            return self._swap(replace(node, parent_stable_id=to))
        if isinstance(node, Facet):
            raise ValueError("a facet is flat and has nowhere to move; change its order with update(sort=...)")
        facets = []
        self.facet(to)  # KeyError for an unknown facet
        for f in self.facets:
            values = tuple(v for v in f.values if v.stable_id != stable_id)
            facets.append(replace(f, values=(*values, replace(node, facet_stable_id=to)) if f.stable_id == to else values))
        return self._with(facets=facets)

    def split(self, stable_id: str, into: Sequence[Category | FacetValue]) -> Taxonomy:
        """Add finer nodes for one that is too broad: children of a category, siblings of a facet value.
        The node itself stays, and so do pins on it, until someone reviews them."""
        node = self.node(stable_id)
        if isinstance(node, Facet):
            raise ValueError("split a facet's values, not the facet")
        if not into or not all(type(n) is type(node) for n in into):
            raise ValueError("split into one or more nodes of the same kind")
        if isinstance(node, Category):
            return self.add(*(replace(n, parent_stable_id=stable_id) for n in into))
        return self.add(*(replace(n, facet_stable_id=node.facet_stable_id) for n in into))

    def merge(self, stable_id: str, into: str, human_decisions: Iterable[HumanDecision] = ()) -> TaxonomyEdit:
        """Fold a node into a survivor. Its children, its decisions and later look-ups of its id go to the survivor."""
        if stable_id == into:
            raise ValueError("a node cannot be merged into itself")
        node, survivor = self.node(stable_id), self.node(into)
        if type(node) is not type(survivor):
            raise ValueError("only two nodes of the same kind can be merged")
        gone = RetiredNode(stable_id, self.path_or_slug(stable_id), into)
        if isinstance(node, Category):
            def reparent(c: Category) -> Category:
                if c.stable_id == into and stable_id in self.tree.ancestors_of(into):
                    return replace(c, parent_stable_id=node.parent_stable_id)  # the survivor takes the merged node's place
                return replace(c, parent_stable_id=into) if c.parent_stable_id == stable_id else c

            edited = self._with(categories=[reparent(c) for c in self.tree.categories if c.stable_id != stable_id], retired=[gone])
        elif isinstance(node, FacetValue):
            edited = self._with(facets=self._without_value(node), retired=[gone])
        else:
            joined = replace(survivor, values=(*survivor.values, *(replace(v, facet_stable_id=into) for v in node.values)))
            edited = self._with(facets=[f for f in self._with_facet(joined) if f.stable_id != stable_id], retired=[gone])
        return self._carry(edited, stable_id, into, self._followed(human_decisions))

    def _followed(self, decisions: Iterable[HumanDecision]) -> tuple[HumanDecision, ...]:
        """The decisions with each target that was merged earlier replaced by the node that stands for it now."""
        out = []
        for d in decisions:
            live = d.target_stable_id and self.resolve(d.target_stable_id)
            if live and live != d.target_stable_id:
                value = self.values.get(live)
                d = replace(d, target_stable_id=live, facet_stable_id=value.facet_stable_id if value else d.facet_stable_id)
            out.append(d)
        return tuple(out)

    def _carry(self, edited: Taxonomy, source: str, survivor: str, decisions: tuple[HumanDecision, ...]) -> TaxonomyEdit:
        """Point decisions about ``source`` at the survivor, and report the ones that then disagree."""
        current = current_decisions(decisions)
        position = {id(d): n for n, d in enumerate(decisions)}  # equal decisions may repeat, so not decisions.index()
        superseded, conflicts = set(), []
        for (item_id, kind, target), mine in current.items():
            theirs = current.get((item_id, kind, survivor))
            if target != source or theirs is None:
                continue
            # one node now carries both verdicts: the later stays, and a real disagreement goes to a person
            keep = max((mine, theirs), key=lambda d: (d.when, position[id(d)]))
            superseded |= {id(d) for d in decisions if (d.item_id, d.target_kind) == (item_id, kind) and d.target_stable_id in (source, survivor) and d is not keep}
            if (mine.decision, mine.role) != (theirs.decision, theirs.role):
                conflicts.append(DecisionConflict(item_id, survivor, (mine, theirs)))

        def moved(d: HumanDecision) -> HumanDecision:
            target = survivor if d.target_stable_id == source else d.target_stable_id
            value = edited.values.get(target) if d.target_kind == "facet_value" else None
            facet = value.facet_stable_id if value else d.facet_stable_id
            return d if (target, facet) == (d.target_stable_id, d.facet_stable_id) else replace(d, target_stable_id=target, facet_stable_id=facet)

        kept = tuple(moved(d) for d in decisions if id(d) not in superseded)
        before = self._crowded(decisions)
        conflicts += [DecisionConflict(item, facet, pins) for (item, facet), pins in edited._crowded(kept).items() if (item, facet) not in before]
        return TaxonomyEdit(edited, kept, tuple(conflicts))

    def _crowded(self, decisions: Iterable[HumanDecision]) -> dict[tuple[str, str], tuple[HumanDecision, ...]]:
        """Items with more than one pinned value in a facet that allows one: {(item, facet): the pins}."""
        pins: dict = {}
        for d in current_decisions(decisions).values():
            value = self.values.get(d.target_stable_id) if d.target_kind == "facet_value" and d.decision == "pinned" else None
            if value and self.facet(value.facet_stable_id).selection == "single":
                pins.setdefault((d.item_id, value.facet_stable_id), []).append(d)
        return {key: tuple(found) for key, found in pins.items() if len(found) > 1}

    def delete(self, stable_id: str, human_decisions: Iterable[HumanDecision] = (), redirect_stable_id: str | None = None) -> TaxonomyEdit:
        """Retire a node. With a redirect this is a merge. Without one it is refused while the node has children
        or a person has pinned an item to it; rejections of it stay on record and do nothing."""
        decisions = self._followed(human_decisions)
        if redirect_stable_id is not None:
            return self.merge(stable_id, redirect_stable_id, decisions)
        node = self.node(stable_id)
        if isinstance(node, Category) and self.tree.children_of(stable_id):
            raise ValueError(f"{self.path_or_slug(stable_id)!r} has children; delete or move them first, or give a redirect")
        going = [stable_id, *(v.stable_id for v in node.values)] if isinstance(node, Facet) else [stable_id]
        pinned = {d.item_id for d in current_decisions(decisions).values() if d.decision == "pinned" and d.target_stable_id in going}
        if pinned:
            raise ValueError(f"{len(pinned)} items are pinned to {self.path_or_slug(stable_id)!r} by a person; give a redirect")
        retired = [RetiredNode(sid, self.path_or_slug(sid)) for sid in going]
        if isinstance(node, Category):
            edited = self._with(categories=[c for c in self.tree.categories if c.stable_id != stable_id], retired=retired)
        elif isinstance(node, Facet):
            edited = self._with(facets=[f for f in self.facets if f.stable_id != stable_id], retired=retired)
        else:
            edited = self._with(facets=self._without_value(node), retired=retired)
        return TaxonomyEdit(edited, decisions)

    # --- projections for scorers ---

    def to_criteria(self, scope: str = "scorable", targets: Sequence[str] | None = None) -> list[Criterion]:
        """The nodes a scorer can be asked about, categories first.

        ``scope``: "scorable" (categories and facet values that may hold items), "categories", "facets", or "all",
        which adds pure containers. ``targets`` narrows it to these ids; a facet's id stands for its values.
        Rejected nodes are never included.
        """
        if scope not in SCOPES:
            raise ValueError(f"scope must be one of {', '.join(SCOPES)}")
        wanted = None
        if targets is not None:
            wanted = set()
            for target in targets:
                try:
                    node = self.node(target)
                except KeyError:
                    raise ValueError(f"unknown target {target!r}") from None
                wanted |= {v.stable_id for v in node.values} if isinstance(node, Facet) else {target}

        def included(node: Category | FacetValue) -> bool:
            return node.status != "rejected" and (node.scorable or scope == "all") and (wanted is None or node.stable_id in wanted)

        out = []
        if scope != "facets":
            for c in self.tree.categories:
                if included(c):
                    path = self.tree.path_of(c.stable_id)
                    out.append(Criterion("category", c.stable_id, None, f"cat:{path}", path, c.description))
        if scope != "categories":
            for f in self.facets:
                if f.status != "rejected":
                    out += [Criterion("facet_value", v.stable_id, f.stable_id, f"facet:{f.slug}/{v.slug}", f"{f.slug}/{v.slug}", v.description)
                            for v in f.values if included(v)]
        return out

    def to_choice_options(
        self,
        scope: str = "scorable",
        targets: Sequence[str] | None = None,
        *,
        include_none: bool = True,
        include_new_category: bool = False,
    ) -> dict[str, str]:
        """{stable id: description} for one Choice question, with ``__none__`` last when ``include_none``.

        Without ``targets`` the options are the categories. One question picks one answer, so targets must be
        all categories or all values of one facet. ``include_new_category`` adds ``__new_category__`` before
        ``__none__`` for category questions so substantive misfits are separated from low-substance items.
        """
        criteria = self.to_criteria("categories" if scope == "scorable" and targets is None else scope, targets)
        if len({(c.kind, c.facet_stable_id) for c in criteria}) > 1:
            raise ValueError("a choice is between categories, or between the values of one facet")
        if include_new_category and any(c.kind != "category" for c in criteria):
            raise ValueError("include_new_category applies to categories, not facet values")
        options = {c.target_stable_id: c.description for c in criteria}
        if include_new_category:
            options[NEW_CATEGORY_CHOICE_KEY] = NEW_CATEGORY_CHOICE_DESC
        if include_none:
            options[NONE_CHOICE_KEY] = NONE_CHOICE_DESC
        if len(options) > MAX_CHOICE_OPTIONS:
            raise ValueError(f"{len(options)} options, but a choice takes at most {MAX_CHOICE_OPTIONS}; shortlist the nearest categories per item first")
        if len(options) < 2:
            raise ValueError("a choice needs at least 2 options")
        return options
