import dataclasses

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from constella.core.lint import lint
from constella.core.models import Category, CategoryTree, Facet, HumanDecision
from constella.core.taxonomy import Taxonomy

from .trees import cat, taxonomy, value


def pin(item, target, at=None, **kw):
    return HumanDecision(item, "category", target, updated_at=at, **kw)


def paths(t):
    return sorted(t.tree.path_of(c.stable_id) for c in t.tree.categories)


def test_paths_and_ancestors():
    tree = taxonomy().tree
    assert tree.path_of("mcp") == "AI/Agents/MCP"
    assert tree.ancestors_of("mcp") == ("agents", "ai")


@pytest.mark.parametrize("bad, message", [
    ([cat("a", "A"), cat("a", "B")], "unique"),
    ([cat("a", "A", "nope")], "unknown parent"),
    ([cat("a", "A", "b"), cat("b", "B", "a")], "ancestor"),
    ([cat("a", "A", "a")], "ancestor"),
    ([cat("a", "A"), cat("b", "a")], "share a parent"),
    ([cat("a", "A/B")], "may not contain"),
    ([cat("a", "A", description=" ")], "description"),
    ([cat("a", "A", description="one\ntwo")], "description"),
])
def test_a_broken_tree_cannot_be_built(bad, message):
    with pytest.raises(ValueError, match=message):
        CategoryTree(tuple(bad))


def test_ids_are_unique_across_categories_and_facets():
    t = taxonomy()
    with pytest.raises(ValueError, match="unique"):
        t.add(cat("repo", "Repo"))


def test_edits_return_a_new_taxonomy():
    t = taxonomy()
    new = t.add(cat("deep", "Deep", "new"), cat("new", "New", "ai"))  # a child may come before its parent
    assert "AI/New/Deep" in paths(new) and "AI/New/Deep" not in paths(t)
    assert new.update("agents", name="Agentic").tree.path_of("mcp") == "AI/Agentic/MCP"
    assert t.tree.path_of("mcp") == "AI/Agents/MCP"
    assert t.move("mcp", "life").tree.path_of("mcp") == "Life/MCP"
    assert t.move("mcp", None).tree.path_of("mcp") == "MCP"
    with pytest.raises(ValueError, match="ancestor"):
        t.move("ai", "mcp")
    with pytest.raises(ValueError, match="stable_id"):
        t.update("ai", stable_id="x")
    with pytest.raises(KeyError):
        t.update("nope", name="x")


def test_facets_have_the_same_operations():
    t = taxonomy()
    t2 = t.add(value("paper", "format", "paper")).update("format", selection="multi").update("repo", slug="code")
    f = t2.facet("format")
    assert f.selection == "multi" and [v.slug for v in f.values] == ["code", "video", "paper"]
    assert [v.stable_id for v in t.move("tots", "format").facet("format").values] == ["repo", "video", "tots"]
    new = t.add(Facet("mood", "mood", "Mood", "How it feels.", values=(value("calm", "mood", "calm"),)))
    assert new.facet("mood").values[0].slug == "calm"
    assert [v.slug for v in t.split("repo", [value("lib", "format", "library")]).facet("format").values] == ["repo", "video", "library"]
    with pytest.raises(ValueError, match="slug"):
        t.add(value("repo2", "format", "repo"))


def test_split_keeps_the_node_and_its_pins():
    t = taxonomy().split("food", [cat("veg", "Veg", "food"), cat("meat", "Meat")])
    assert {"Life/Food", "Life/Food/Veg", "Life/Food/Meat"} <= set(paths(t))


def test_delete_is_refused_while_a_person_has_pinned_it():
    t = taxonomy()
    with pytest.raises(ValueError, match="pinned"):
        t.delete("food", [pin("i1", "food")])
    # an older pin that was later withdrawn does not hold the node
    withdrawn = [pin("i1", "food", "2026-01-01"), pin("i1", "food", "2026-02-01", decision="rejected")]
    edit = t.delete("food", withdrawn)
    assert "Life/Food" not in paths(edit.taxonomy)
    assert list(edit.human_decisions) == withdrawn  # nothing vanishes
    retired = edit.taxonomy.retired[0]
    assert (retired.stable_id, retired.path, retired.redirect_stable_id) == ("food", "Life/Food", None)
    with pytest.raises(ValueError, match="retired"):
        edit.taxonomy.add(cat("food", "Food again"))


def test_delete_needs_an_empty_branch_or_a_redirect():
    t = taxonomy()
    with pytest.raises(ValueError, match="children"):
        t.delete("agents")
    edit = t.delete("agents", [pin("i1", "agents")], redirect_stable_id="rag")
    assert edit.taxonomy.tree.path_of("mcp") == "AI/RAG/MCP"
    assert edit.human_decisions == (pin("i1", "rag"),)


def test_merge_moves_pins_and_reports_clashes():
    decisions = [pin("i1", "rag"), pin("i2", "rag", "2026-01-01"), pin("i2", "agents", "2026-02-01", decision="rejected"), pin("i3", "food"),
                 pin("i4", "rag", "2026-01-01"), pin("i4", "agents", "2026-03-01")]
    edit = taxonomy().merge("rag", "agents", decisions)
    assert "AI/RAG" not in paths(edit.taxonomy) and edit.taxonomy.resolve("rag") == "agents"
    assert edit.human_decisions == (pin("i1", "agents"), pin("i2", "agents", "2026-02-01", decision="rejected"), pin("i3", "food"), pin("i4", "agents", "2026-03-01"))
    (clash,) = edit.conflicts
    assert clash.item_id == "i2" and [d.decision for d in clash.decisions] == ["pinned", "rejected"]


def test_merge_into_a_descendant_lifts_the_survivor():
    edit = taxonomy().merge("ai", "agents")
    assert paths(edit.taxonomy) == ["Agents", "Agents/MCP", "Agents/RAG", "Box", "Life", "Life/Food", "Life/Travel"]


def test_merge_of_facet_values_and_of_facets():
    fpin = lambda item, v, f: HumanDecision(item, "facet_value", v, f)  # noqa: E731
    edit = taxonomy().merge("video", "repo", [fpin("i1", "video", "format")])
    assert [v.stable_id for v in edit.taxonomy.facet("format").values] == ["repo"]
    assert edit.human_decisions == (fpin("i1", "repo", "format"),)

    # a multi facet folded into a single one: an item pinned in both now has one pin too many
    edit = taxonomy().merge("project", "format", [fpin("i1", "kosha", "project"), fpin("i1", "repo", "format"), fpin("i2", "tots", "project")])
    assert [v.stable_id for v in edit.taxonomy.facet("format").values] == ["repo", "video", "kosha", "tots"]
    assert {d.facet_stable_id for d in edit.human_decisions} == {"format"} and len(edit.human_decisions) == 3
    assert [c.item_id for c in edit.conflicts] == ["i1"]
    with pytest.raises(ValueError, match="same kind"):
        taxonomy().merge("repo", "ai")


def test_deleting_a_facet_checks_its_values():
    with pytest.raises(ValueError, match="pinned"):
        taxonomy().delete("format", [HumanDecision("i1", "facet_value", "repo", "format")])
    edit = taxonomy().delete("format")
    assert [r.stable_id for r in edit.taxonomy.retired] == ["format", "repo", "video"]


def test_redirects_are_followed():
    t = taxonomy().merge("rag", "agents").taxonomy.merge("agents", "mcp").taxonomy
    assert t.resolve("rag") == "mcp" and t.resolve("mcp") == "mcp" and t.resolve("nope") is None


def test_criteria():
    t = taxonomy()
    keys = [c.key for c in t.to_criteria()]
    assert keys == ["cat:AI", "cat:AI/Agents", "cat:AI/Agents/MCP", "cat:AI/RAG", "cat:Life", "cat:Life/Food", "cat:Life/Travel",
                    "facet:format/repo", "facet:format/video", "facet:project/kosha", "facet:project/tots"]
    assert [c.key for c in t.to_criteria("categories")] == keys[:7] and [c.key for c in t.to_criteria("facets")] == keys[7:]
    assert [c.key for c in t.to_criteria(targets=["format", "mcp", "box"])] == ["cat:AI/Agents/MCP", "facet:format/repo", "facet:format/video"]
    assert "cat:AI/RAG" not in [c.key for c in t.update("rag", status="rejected").to_criteria("all")]
    assert "cat:Box" in [c.key for c in t.to_criteria("all")]
    with pytest.raises(ValueError, match="unknown"):
        t.to_criteria(targets=["nope"])
    with pytest.raises(ValueError, match="scope"):
        t.to_criteria("everything")


def test_choice_options():
    t = taxonomy()
    options = t.to_choice_options()
    assert list(options) == ["ai", "agents", "mcp", "rag", "life", "food", "travel", "__none__"]
    assert options["mcp"] == t.tree.by_id["mcp"].description and "above" not in options["__none__"]
    with_new = t.to_choice_options(include_new_category=True)
    assert list(with_new) == ["ai", "agents", "mcp", "rag", "life", "food", "travel", "__new_category__", "__none__"]
    assert "new category" in with_new["__new_category__"]
    assert list(t.to_choice_options(targets=["format"], include_none=False)) == ["repo", "video"]
    with pytest.raises(ValueError, match="not facet values"):
        t.to_choice_options(targets=["format"], include_new_category=True)
    with pytest.raises(ValueError, match="one facet"):
        t.to_choice_options(targets=["repo", "mcp"])
    with pytest.raises(ValueError, match="at least 2"):
        t.to_choice_options(targets=["mcp"], include_none=False)
    big = Taxonomy(CategoryTree(tuple(cat(f"c{n}", f"C{n}") for n in range(255))))
    assert len(big.to_choice_options(include_none=False)) == 255
    with pytest.raises(ValueError, match="shortlist"):
        big.to_choice_options()
    just_under = Taxonomy(CategoryTree(tuple(cat(f"c{n}", f"C{n}") for n in range(253))))
    assert len(just_under.to_choice_options(include_new_category=True)) == 255
    too_big = Taxonomy(CategoryTree(tuple(cat(f"c{n}", f"C{n}") for n in range(254))))
    with pytest.raises(ValueError, match="shortlist"):
        too_big.to_choice_options(include_new_category=True)


@pytest.mark.parametrize("description, rules", [
    ("Building LLM agents, for example a tool-calling loop.", []),
    ("Mainly AI, not robotics", ["hedge", "negation", "no_example"]),
    ("Primarily databases, for example Postgres.", ["hedge"]),
    ("Recipes except desserts, for example dal.", ["negation"]),
    ("Useful for game ideas, for example a shader demo.", ["hypothetical"]),
    ("Posts about cooking.", ["no_example"]),
    ("Notes on notable people, e.g. scientists.", []),
    ("Tools, such as linters, excluding editors.", ["negation"]),
    ("It could be a paper, for example a preprint.", ["hypothetical"]),
    ("Long, for example " + "x" * 200, ["too_long"]),
])
def test_lint_warns_and_never_blocks(description, rules):
    t = Taxonomy(CategoryTree((cat("a", "A", description=description),)))
    assert [w.rule for w in lint(t)] == rules


def test_lint_flags_siblings_with_the_same_description():
    t = Taxonomy(CategoryTree((cat("a", "A", description="Cats, for example tabbies."), cat("b", "B", description="cats, for example Tabbies."))))
    assert [(w.stable_id, w.rule) for w in lint(t)] == [("b", "same_as_sibling")]


NODES = [c.stable_id for c in taxonomy().tree.categories]
EDIT = st.tuples(st.sampled_from(["rename", "move", "merge", "delete"]), st.sampled_from(NODES), st.sampled_from([*NODES, None]))
DECISIONS = st.lists(st.builds(pin, st.sampled_from(["i1", "i2"]), st.sampled_from(NODES), st.sampled_from([None, "2026-01-01", "2026-01-02"]),
                               decision=st.sampled_from(["pinned", "rejected", "rejected_subtree"])), max_size=6)


@given(st.lists(EDIT, max_size=8), DECISIONS)
@example([("merge", "agents", "mcp"), ("delete", "mcp", "ai")], [pin("i1", "agents", decision="rejected")])
def test_any_sequence_of_edits_keeps_a_valid_tree_and_every_decision(edits, decisions):
    t, held, clashed = taxonomy(), tuple(decisions), []
    for n, (op, a, b) in enumerate(edits):
        ids = set(t.tree.by_id)
        try:
            if op == "rename":
                t = t.update(a, name=f"N{n}")
                assert set(t.tree.by_id) == ids
            elif op == "move":
                t = t.move(a, b)
                assert set(t.tree.by_id) == ids
            else:
                edit = t.merge(a, b, held) if op == "merge" else t.delete(a, held)
                t, held = edit.taxonomy, edit.human_decisions
                clashed += [d for c in edit.conflicts for d in c.decisions]
                assert set(t.tree.by_id) == ids - {a}
        except (ValueError, KeyError):
            continue
        CategoryTree(t.tree.categories)  # still passes every rule
    redirects = {r.stable_id: r.redirect_stable_id for r in t.retired}
    # each decision is still held, or superseded by the same verdict on the survivor, or reported as a clash
    for d in decisions:
        target = d.target_stable_id
        while redirects.get(target):  # the last node it was merged into, which may itself be deleted since
            target = redirects[target]
        same_item = [h for h in held if h.item_id == d.item_id and h.target_stable_id == target]
        assert same_item, "the item lost every decision about this node"
        assert any(h.decision == d.decision for h in same_item) or any(c.item_id == d.item_id and c.decision == d.decision for c in clashed) \
            or sum(x.item_id == d.item_id and x.target_stable_id == d.target_stable_id for x in decisions) > 1


def test_models_are_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        taxonomy().tree.categories[0].name = "x"
    assert isinstance(taxonomy().tree.categories[0], Category)


def test_merge_keeps_the_later_of_two_verdicts_when_one_was_given_twice():
    held = (pin("i1", "rag"), pin("i1", "agents", decision="rejected"), pin("i1", "rag"))  # no dates: the last entry is the latest
    edit = taxonomy().merge("rag", "agents", held)
    assert {(d.target_stable_id, d.decision) for d in edit.human_decisions} == {("agents", "pinned")}


def test_edits_follow_decisions_that_still_name_a_merged_node():
    t = taxonomy().merge("rag", "agents").taxonomy  # the caller kept its decisions as they were
    with pytest.raises(ValueError, match="pinned"):
        t.delete("mcp", [pin("i1", "mcp")])
    leaf = t.merge("mcp", "agents").taxonomy
    with pytest.raises(ValueError, match="1 items are pinned"):
        leaf.delete("agents", [pin("i1", "rag")])
    assert leaf.delete("agents", [pin("i1", "rag"), pin("i1", "agents", decision="rejected")]).taxonomy.resolve("rag") is None
    edit = leaf.merge("agents", "food", [pin("i1", "rag"), pin("i1", "food", decision="rejected")])
    assert [d.target_stable_id for d in edit.human_decisions] == ["food"] and len(edit.conflicts) == 1
