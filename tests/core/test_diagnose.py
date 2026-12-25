from constella.core.assign import assign
from constella.core.diagnose import audit_sample, diagnose, tree_hints
from constella.core.models import Assignment, CategoryMatch, FacetMatch, HumanDecision

from .trees import cat, taxonomy

T = taxonomy(None)


def spread():
    scores = {f"a{n}": {"rag": .95, "food": .92} for n in range(4)}
    scores |= {f"b{n}": {"rag": .85} for n in range(2)}
    scores |= {f"c{n}": {"travel": .7, "repo": .9} for n in range(3)}
    scores |= {f"d{n}": {"travel": .75} for n in range(5)}
    scores |= {f"e{n}": {} for n in range(6)}
    return assign(scores, T, human_decisions=[HumanDecision("e0", "category", "life")])


def test_tree_hints_from_counts():
    hints = tree_hints(spread(), T)
    assert hints["sizes"] == {"ai": 0, "agents": 0, "mcp": 0, "rag": 6, "life": 1, "food": 4, "travel": 0, "box": 0}
    assert hints["empty"] == ["ai", "agents", "mcp", "travel"]  # a pure container is meant to be empty
    assert hints["broad"] == [("rag", 0.3)]  # 6 of 20 items
    assert hints["overlap"] == [("food", "rag", 4, 1.0)]


def test_an_ancestor_does_not_count_as_overlap():
    scores = {n: {"ai": .9, "agents": .9} for n in "abcd"}
    assert tree_hints(assign(scores, T, suppress_ancestors=False), T)["overlap"] == []


def test_diagnose_counts():
    d = diagnose(spread(), T)
    assert d["items"] == 20
    assert d["dispositions"] == {"placed": 7, "facet_only": 3, "unplaced": 5, "unscored": 5, "skipped": 0}
    assert d["doubtful"] == 2 and d["multi_category"] == 4
    assert d["near_misses"] == [("travel", 8)]
    assert d["facet_values"] == {"repo": 3, "video": 0, "kosha": 0, "tots": 0}
    assert d["sources"] == {"human": 1, "classifier": 10}
    assert d["hints"]["broad"] == [("rag", 0.3)]


def test_audit_sample_is_seeded_and_reaches_small_categories():
    a = spread()
    first = audit_sample(a, per_category=2, seed=3)
    assert first == audit_sample(a, per_category=2, seed=3)
    assert set(first) == {"rag", "food"} and all(len(v) == 2 for v in first.values())  # the human pin on life is not audited
    assert len(audit_sample(a, per_category=50)["rag"]) == 6
    assert any(audit_sample(a, per_category=2, seed=s) != first for s in range(10))


def test_new_categories_show_up():
    t = T.add(cat("new", "New"))
    assert "new" in tree_hints(spread(), t)["empty"]


def test_assignments_from_before_a_merge_or_a_delete():
    t = taxonomy().merge("rag", "agents").taxonomy.delete("travel").taxonomy.delete("video").taxonomy
    old = {
        "a": Assignment("a", [CategoryMatch("rag", "primary"), CategoryMatch("travel", "secondary")], {"format": [FacetMatch("format", "video")]}),
        "b": Assignment("b", [CategoryMatch("agents", "primary")]),
        "c": Assignment("c", near_misses=[("travel", 0.7), ("rag", 0.6)], evaluated_hash="h"),
    }
    found = diagnose(old, t)
    assert found["hints"]["sizes"]["agents"] == 2 and "travel" not in found["hints"]["sizes"] and "rag" not in found["hints"]["sizes"]
    assert found["facet_values"] == {"repo": 0, "kosha": 0, "tots": 0} and found["near_misses"] == [("agents", 1)]


def test_two_values_merged_into_one_count_an_item_once():
    old = {i: Assignment(i, facets={"project": [FacetMatch("project", "kosha"), FacetMatch("project", "tots")]}) for i in "ab"}
    assert diagnose(old, taxonomy().merge("kosha", "tots").taxonomy)["facet_values"]["tots"] == 2


def test_diagnose_lists_items_needing_new_category():
    out = assign({"b": {"rag": .9}, "a": {"food": .8}, "c": {"rag": .9}}, T, choice_selections={"b": "__new_category__", "a": "__new_category__", "c": "__none__"})
    assert diagnose(out, T)["needs_new_category"] == ["a", "b"]
