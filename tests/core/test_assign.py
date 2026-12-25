from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from constella.core.assign import assign, shortlist, shortlist_criteria
from constella.core.models import Assignment, CategoryMatch, FacetMatch, HumanDecision

from .trees import taxonomy

T = taxonomy()


def pin(target, decision="pinned", at=None, item="i", **kw):
    return HumanDecision(item, "category", target, decision=decision, updated_at=at, **kw)


def fpin(target, decision="pinned", at=None):
    return HumanDecision("i", "facet_value", target, decision=decision, updated_at=at)


def state(which, at=None):
    return HumanDecision("i", "state", None, pinned_state=which, updated_at=at)


def agent(*targets, source="agent", facets=None, **kw):
    roles = ["primary", "secondary", "other", "other"]
    return Assignment("i", [CategoryMatch(t, r, None, source) for t, r in zip(targets, roles)], facets or {}, **kw)


def run(scores=None, tax=T, **kw):
    a = assign({"i": scores} if scores is not None else {}, tax, **kw)["i"]
    cats = [(m.category_stable_id, m.role, m.source) for m in a.categories]
    return a, cats


C, H, A = "classifier", "human", "agent"

# (what it shows, scores, keyword arguments, expected categories, expected disposition)
CASES = [
    ("best two pass", {"rag": .95, "food": .85, "life": .3}, {}, [("rag", "primary", C), ("food", "secondary", C)], "placed"),
    ("deepest wins", {"ai": .95, "mcp": .82}, {}, [("mcp", "primary", C)], "placed"),
    ("a human pin on the ancestor stays", {"mcp": .82}, {"human_decisions": [pin("ai")]}, [("ai", "primary", H), ("mcp", "secondary", C)], "placed"),
    ("a human pin below removes a classifier ancestor", {"ai": .99}, {"human_decisions": [pin("mcp")]}, [("mcp", "primary", H)], "placed"),
    ("nothing passes", {"rag": .79}, {}, [], "unplaced"),
    ("never scored", {}, {}, [], "unscored"),
    ("choice abstains, agent label stays", {"rag": .9}, {"choice_selections": {"i": "__none__"}, "agent_proposals": [agent("food")]}, [("food", "primary", A)], "placed"),
    ("choice abstains", None, {"choice_selections": {"i": "__none__"}}, [], "unplaced"),
    ("choice flags new category, agent label stays", {"rag": .9}, {"choice_selections": {"i": "__new_category__"}, "agent_proposals": [agent("food")]}, [("food", "primary", A)], "placed"),
    ("choice flags new category", {"rag": .9}, {"choice_selections": {"i": "__new_category__"}}, [], "unplaced"),
    ("choice winner without a score", None, {"choice_selections": {"i": "rag"}}, [("rag", "primary", C)], "placed"),
    ("choice winner under the cut-off", {"rag": .6, "food": .2}, {"choice_selections": {"i": "rag"}}, [], "unplaced"),
    ("a rejection blocks only that category", {"agents": .99, "mcp": .9}, {"human_decisions": [pin("agents", "rejected")]}, [("mcp", "primary", C)], "placed"),
    ("a blocked branch, with one pin inside it", {"agents": .99, "rag": .9, "food": .85}, {"human_decisions": [pin("ai", "rejected_subtree"), pin("mcp")]},
     [("mcp", "primary", H), ("food", "secondary", C)], "placed"),
    ("a container is never filled by a scorer", {"box": .99}, {"agent_proposals": [agent("box")]}, [], "unplaced"),
    ("pinned as uncategorized", {"rag": .99}, {"human_decisions": [pin("food", at="2026-01-01"), state("unplaced", "2026-02-01")]}, [], "unplaced"),
]


@pytest.mark.parametrize("name, scores, kwargs, categories, disposition", CASES, ids=[c[0] for c in CASES])
def test_reconciliation(name, scores, kwargs, categories, disposition):
    a, got = run(scores, **kwargs)
    assert got == categories and a.derived_disposition == disposition


def test_the_latest_human_decision_wins():
    assert run({}, human_decisions=[pin("food", "rejected", "2026-02-01"), pin("food", at="2026-01-01")])[1] == []
    assert run({}, human_decisions=[pin("food", "rejected"), pin("food")])[1] == [("food", "primary", H)]  # a tie goes to the later entry
    # the zone counts: 01:00+05:30 is before 00:00Z
    assert run({}, human_decisions=[pin("food", at="2026-01-01T00:00:00Z"), pin("food", "rejected", "2026-01-01T01:00:00+05:30")])[1] == [("food", "primary", H)]
    # a category pinned after "uncategorized" takes the item back
    assert run({}, human_decisions=[state("unplaced", "2026-01-01"), pin("food", at="2026-02-01")])[1] == [("food", "primary", H)]


def test_cap_and_secondary_cut():
    scores = {"rag": .9, "food": .85, "travel": .84}
    assert len(run(scores)[1]) == 2  # the tree's own limit
    assert len(run(scores, max_categories=1)[1]) == 1
    assert [c[0] for c in run(scores, secondary_accept=.9)[1]] == ["rag"]
    assert [c[0] for c in run(scores, tax=taxonomy(None))[1]] == ["rag", "food", "travel"]
    pins = [pin("rag"), pin("food"), pin("travel")]
    a, got = run({"mcp": .99}, max_categories=1, human_decisions=pins)
    assert [c[0] for c in got] == ["food", "rag", "travel"]  # pins outlive the cap, and nothing is added after them


def test_human_roles():
    two = [pin("rag", role="primary", at="2026-01-01"), pin("food", role="primary", at="2026-02-01")]
    assert run({}, human_decisions=two)[1] == [("food", "primary", H), ("rag", "secondary", H)]
    # a person said "secondary", so the best other match may be primary
    assert run({"rag": .9}, human_decisions=[pin("food", role="secondary")])[1] == [("rag", "primary", C), ("food", "secondary", H)]
    assert run({}, human_decisions=[pin("food", role="secondary")])[1] == [("food", "primary", H)]


def test_agent_labels_come_before_classifier_ones_and_need_no_cutoff():
    assert run({"rag": .99}, agent_proposals=[agent("travel", "food")], max_categories=3)[1] == [("travel", "primary", A), ("food", "secondary", A), ("rag", "other", C)]
    assert run({}, agent_proposals=[agent("food")], human_decisions=[pin("food", "rejected")])[1] == []
    with pytest.raises(ValueError, match="human"):
        run({}, agent_proposals=[agent("food", source="human")])


def test_facets():
    scores = {"repo": .85, "video": .95, "kosha": .9, "tots": .81}
    a, _ = run(scores)
    assert {k: [m.facet_value_stable_id for m in v] for k, v in a.facets.items()} == {"format": ["video"], "project": ["kosha", "tots"]}
    assert a.derived_disposition == "facet_only"
    a, _ = run(scores, human_decisions=[fpin("repo", at="2026-01-01"), fpin("kosha", "rejected")])
    assert {k: [(m.facet_value_stable_id, m.source) for m in v] for k, v in a.facets.items()} == {"format": [("repo", H)], "project": [("tots", C)]}
    a, _ = run({}, human_decisions=[fpin("video", at="2026-02-01"), fpin("repo", at="2026-01-01")])
    assert [m.facet_value_stable_id for m in a.facets["format"]] == ["video"]  # one value only: the latest pin
    a, _ = run(scores, facet_accept={"project": .95})
    assert list(a.facets) == ["format"]  # a facet that is not named keeps the default
    a, _ = run({}, agent_proposals=[agent(facets={"format": [FacetMatch("format", "repo", None, "agent")]})])
    assert a.facets["format"][0].source == "agent"


def test_facet_scores_alone_do_not_mean_the_categories_were_checked():
    assert run({"repo": .1})[0].derived_disposition == "unscored"
    assert run({"repo": .1, "rag": .1})[0].derived_disposition == "unplaced"


def test_skipping():
    a, got = run({"rag": .9}, skipped_ids={"i"}, human_decisions=[pin("food")])
    assert a.derived_disposition == "skipped" and got == [("food", "primary", H)]
    a, got = run({"rag": .9}, human_decisions=[state("skipped")])
    assert a.derived_disposition == "skipped" and got == []


def test_doubtful_and_near_misses():
    a, _ = run({"rag": .85, "food": .95, "ai": .7, "travel": .6, "life": .5, "mcp": .4, "repo": .82})
    assert a.doubtful_criterion_keys == ["cat:AI/RAG", "facet:format/repo"]
    assert a.near_misses == [("ai", .7), ("travel", .6), ("life", .5)]
    a, _ = run({"rag": .7, "food": .6}, human_decisions=[pin("rag", "rejected")])
    assert a.near_misses == [("food", .6)]


def test_hashes_and_merged_ids():
    assert run({"rag": .1}, classification_hashes={"i": "abc"})[0].evaluated_hash == "abc"
    merged = T.merge("rag", "agents").taxonomy
    assert run({}, tax=merged, human_decisions=[pin("rag")])[1] == [("agents", "primary", H)]  # a pin on a merged id follows it
    assert run({"rag": .99}, tax=merged)[1] == []  # a score for a retired id does not
    with pytest.raises(ValueError, match="unknown"):
        run({}, human_decisions=[pin("nope")])


@pytest.mark.parametrize("score", [float("nan"), 1.5, -0.1])
def test_scores_must_be_probabilities(score):
    with pytest.raises(ValueError, match="between 0 and 1"):
        run({"rag": score})


# --- rules that hold for every input ---

CATS = [c.stable_id for c in T.tree.categories]
VALUES = list(T.values)
SCORES = st.dictionaries(st.sampled_from(CATS + VALUES), st.floats(0, 1), max_size=10)
TIMES = st.sampled_from([None, "2026-01-01", "2026-01-02", "2026-01-03"])
DECISIONS = st.lists(st.one_of(
    st.builds(lambda t, d, at: pin(t, d, at), st.sampled_from(CATS), st.sampled_from(["pinned", "rejected", "rejected_subtree"]), TIMES),
    st.builds(lambda t, d, at: fpin(t, d, at), st.sampled_from(VALUES), st.sampled_from(["pinned", "rejected"]), TIMES),
    st.builds(state, st.sampled_from(["unplaced", "skipped"]), TIMES)), max_size=6)
PROPOSALS = st.lists(st.lists(st.sampled_from(CATS), min_size=1, max_size=3, unique=True).map(lambda t: agent(*t)) | st.just(agent(skipped=True)), max_size=2)
CHOICE = st.none() | st.sampled_from([*CATS, "__none__", "__new_category__"])
CAP = st.none() | st.integers(1, 3)


@given(SCORES, DECISIONS, PROPOSALS, CHOICE, CAP, st.floats(0.05, 1), st.randoms())
def test_invariants(scores, decisions, proposals, choice, cap, accept, rnd):
    kwargs = dict(accept=accept, max_categories=cap, human_decisions=decisions, agent_proposals=proposals, choice_selections={"i": choice} if choice else None)
    a = assign({"i": scores}, T, **kwargs)["i"]
    shuffled = list(scores.items())
    rnd.shuffle(shuffled)
    assert assign({"i": dict(shuffled)}, T, **kwargs)["i"] == a  # mapping order does not matter

    order = {id(d): (d.when, n) for n, d in enumerate(decisions)}
    latest = {}
    for d in decisions:
        key = (d.target_kind, d.target_stable_id)
        if key not in latest or order[id(d)] > order[id(latest[key])]:
            latest[key] = d
    pins = {t: d for (kind, t), d in latest.items() if kind == "category" and d.decision == "pinned"}
    states = [d for (kind, _), d in latest.items() if kind == "state"]
    placed = {m.category_stable_id: m for m in a.categories}
    standing = {t for t, d in pins.items() if not states or order[id(d)] > order[id(states[0])]}  # the later of a state and a pin wins
    if standing or not states:
        assert {t for t, m in placed.items() if m.source == "human"} == standing
    else:
        assert not placed and a.derived_disposition in (states[0].pinned_state, "facet_only")

    facet_pinned = any(kind == "facet_value" and d.decision == "pinned" for (kind, _), d in latest.items())
    if standing or facet_pinned or states:  # an agent may set an item aside only where no person has said anything about where it goes
        assert a.skipped == (not standing and bool(states) and states[0].pinned_state == "skipped")
    else:
        assert a.skipped == any(p.skipped for p in proposals)

    others = [m for m in a.categories if m.source != "human"]
    for m in others:
        t = m.category_stable_id
        up = T.tree.ancestors_of(t)
        assert T.tree.by_id[t].scorable
        assert ("category", t) not in latest or latest["category", t].decision == "pinned"
        assert not any(latest.get(("category", x)) and latest["category", x].decision == "rejected_subtree" for x in up)
        assert not any(t in T.tree.ancestors_of(x) for x in placed)  # nothing deeper beside it
        assert choice not in ("__none__", "__new_category__") or m.source != "classifier"
    assert a.needs_new_category == (choice == "__new_category__" and not a.categories and not a.skipped and (bool(standing) or not states))
    limit = cap or T.tree.max_categories
    assert len(others) <= max(0, limit - (len(placed) - len(others)))
    assert [m.role for m in a.categories] == ["primary", "secondary", "other", "other", "other", "other", "other"][: len(a.categories)]
    assert len(a.facets.get("format", [])) <= 1
    assert a.derived_disposition in ("placed", "facet_only", "unplaced", "unscored", "skipped")


@given(SCORES, st.floats(0, 1), st.floats(0, 1))
def test_a_higher_cutoff_never_adds_a_match(scores, x, y):
    low, high = sorted((x, y))
    tax = replace(T, tree=replace(T.tree, max_categories=None))
    ids = lambda cut: {m.category_stable_id for m in assign({"i": scores}, tax, accept=cut, suppress_ancestors=False)["i"].categories}  # noqa: E731
    assert ids(high) <= ids(low)


# --- shortlists ---


def test_shortlist_nearest_first():
    labels = np.eye(4, dtype=np.float32)
    items = np.array([[1, 0.5, 0.1, 0], [0, 0, 0.2, 5]], dtype=np.float32)
    assert shortlist(items, labels, n=2).tolist() == [[0, 1], [3, 2]]
    assert shortlist(items, labels, n=8).shape == (2, 4)  # never more than there are labels


def test_categories_and_facets_are_shortlisted_separately():
    criteria = T.to_criteria()
    vectors = np.eye(len(criteria), dtype=np.float32)
    items = np.full((1, len(criteria)), 0.0, dtype=np.float32)
    items[0, 7:] = [.9, .8, .7, .6]  # nearest to every facet value
    items[0, 2] = .1
    out = shortlist_criteria(["i"], items, criteria, vectors, n_categories=1, n_facet_values=2)
    assert out == {"i": ["mcp", "repo", "video"]}
    assert shortlist_criteria(["i"], items, criteria, vectors, n_categories=1)["i"] == ["mcp", *VALUES]


@pytest.mark.parametrize("kind, target", [("category", "repo"), ("category", "format"), ("facet_value", "mcp"), ("facet_value", "format")])
@pytest.mark.parametrize("decision", ["pinned", "rejected"])
def test_a_decision_must_name_a_node_of_its_own_kind(kind, target, decision):
    with pytest.raises(ValueError, match="is not a"):
        run(human_decisions=[HumanDecision("i", kind, target, decision=decision)])


def test_a_state_ends_the_pins_made_before_it():
    assert run(human_decisions=[pin("mcp", at="2026-01-01"), state("unplaced", "2026-01-02"), pin("food", at="2026-01-03")])[1] == [("food", "primary", H)]


def test_an_item_that_was_not_read_in_full_is_not_called_unplaced():
    scores = {"i": {"food": 0.1}, "j": {"food": 0.1}}
    out = assign(scores, T, classification_hashes={"j": "h"})
    assert (out["i"].derived_disposition, out["i"].evaluated_hash, out["j"].derived_disposition) == ("unscored", None, "unplaced")
    assert assign(scores, T)["i"].derived_disposition == "unplaced"  # nothing was said about hashes
    assert run({"food": 0.1}, human_decisions=[state("unplaced")], classification_hashes={})[0].derived_disposition == "unplaced"


@pytest.mark.parametrize("decision, disposition", [(state("unplaced"), "unplaced"), (fpin("repo"), "facet_only"), (pin("food"), "placed"), (state("skipped"), "skipped")])
def test_an_agent_cannot_set_aside_what_a_person_decided(decision, disposition):
    a, _ = run(human_decisions=[decision], agent_proposals=[agent(skipped=True)])
    assert a.derived_disposition == disposition
