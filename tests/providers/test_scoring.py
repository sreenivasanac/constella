import json

import pytest

from constella.core import assign
from constella.core.models import Item
from constella.providers import BudgetExceeded, DiskCache, JevError, estimate_items, score_items

from ..core.trees import cat, taxonomy
from .fakes import fake

T = taxonomy()
ITEMS = [Item("a", "my mcp server", title="Server"), Item("b", "a food and travel diary"), Item("c", "tax forms"), Item("s", "my food password", sensitive=True)]


def by_word(name, q, shared):
    """Yes when the last word of the category's path, or the facet value, is in the item's text."""
    if q["type"] == "choice":
        options = [o for o in q["criteria"] if o.split("/")[-1].lower() in shared.lower()]
        winner = options[0] if options else "uncategorized"
        return {"type": "choice", "choice": winner, "confidence": 0.9, "probabilities": {o: 0.9 if o == winner else 0.1 / (len(q["criteria"]) - 1) for o in q["criteria"]}}
    return {"type": "noul", "noul": 0.95 if q["instructions"].split('"')[1].split("/")[-1].lower() in shared.lower() else 0.05}


def test_yes_no_round():
    calls = []
    run = score_items(fake("gemini", by_word, calls), ITEMS, T, shortlist={i.id: ["mcp", "food", "travel", "repo"] for i in ITEMS})
    out = assign(run.scores, T, classification_hashes=run.classification_hashes)
    assert [list(out[i].category_ids()) for i in "abc"] == [["mcp"], ["food", "travel"], []]
    assert out["c"].derived_disposition == "unplaced" and out["s"].derived_disposition == "unscored"
    assert len(calls) == 3 and run.spend.asked == 12  # one request per item
    assert run.withheld_ids == ["s"] and "password" not in json.dumps(calls)
    first = calls[0]["questions"]["q0"]
    assert calls[0]["input"] == "Server\nmy mcp server"
    assert first["instructions"] == f'Does this item belong under "AI/Agents/MCP"? Definition: {T.tree.by_id["mcp"].description}'
    assert calls[0]["questions"]["q3"]["instructions"].startswith('Is the format of this item "repo"?')


def test_choice_round_keeps_facets_as_yes_no():
    calls = []
    run = score_items(fake("gemini", by_word, calls), ITEMS, T, kind="choice")
    assert run.choice_selections == {"a": "mcp", "b": "food", "c": "__none__"}
    assert [q["type"] for q in calls[0]["questions"].values()] == ["choice", "noul", "noul", "noul", "noul"]
    criteria = calls[0]["questions"]["q0"]["criteria"]
    assert "Box" not in criteria and "needs_new_category" in criteria and "uncategorized" in criteria
    out = assign(run.scores, T, choice_selections=run.choice_selections)
    assert [list(out[i].category_ids()) for i in "abc"] == [["mcp"], ["food"], []] and out["c"].derived_disposition == "unplaced"
    assert "__none__" not in run.scores["a"] and "__new_category__" not in run.scores["a"]
    assert "a" in run.new_category_scores

    calls.clear()
    score_items(fake("gemini", by_word, calls), ITEMS[:1], T, kind="choice", include_new_category=False)
    assert "needs_new_category" not in calls[0]["questions"]["q0"]["criteria"]


def test_choice_round_tracks_needs_new_category_without_forcing_fit():
    def flag_tax(name, q, shared):
        if q["type"] == "choice":
            winner = "needs_new_category" if "tax" in shared else "uncategorized"
            probs = {o: 0.8 if o == winner else 0.2 / (len(q["criteria"]) - 1) for o in q["criteria"]}
            return {"type": "choice", "choice": winner, "confidence": 0.8, "probabilities": probs}
        return by_word(name, q, shared)

    run = score_items(fake("typesafe", flag_tax), [ITEMS[2]], T, kind="choice")
    assert run.choice_selections == {"c": "__new_category__"}
    assert run.new_category_scores == {"c": 0.8}
    assert "__new_category__" not in run.scores["c"] and "__none__" not in run.scores["c"]
    out = assign(run.scores, T, choice_selections=run.choice_selections, classification_hashes=run.classification_hashes)
    assert out["c"].derived_disposition == "unplaced" and out["c"].needs_new_category is True


def test_sensitive_items_may_go_to_a_server_on_this_computer():
    run = score_items(fake("local", by_word), ITEMS, T, shortlist={i.id: ["food"] for i in ITEMS})
    assert run.withheld_ids == [] and run.scores["s"] == {"food": 0.95}


def test_a_second_round_asks_only_what_changed(tmp_path):
    calls, cache = [], DiskCache(tmp_path / "c.sqlite")
    client = fake("gemini", by_word, calls)
    score_items(client, ITEMS, T, cache=cache)
    asked = score_items(client, ITEMS, T, cache=cache).spend
    assert asked.asked == 0 and asked.cached == 33
    edited = T.add(cat("tax", "Tax", "life")).update("food", description="Meals, for example a dal recipe.")
    assert estimate_items(client, ITEMS, edited, cache=cache).asked == 6
    calls.clear()
    score_items(client, ITEMS, edited, cache=cache)
    assert sorted(q["instructions"].split('"')[1] for q in calls[0]["questions"].values()) == ["Life/Food", "Life/Tax"]


def test_one_unanswered_question_does_not_stop_the_round():
    def flaky(name, q, shared):
        return None if "tax" in shared and "Food" in q["instructions"] else by_word(name, q, shared)

    run = score_items(fake("gemini", flaky), ITEMS, T, shortlist={i.id: ["food", "mcp"] for i in ITEMS})
    assert run.failed_ids == ["c"] and run.scores["c"] == {"mcp": 0.05} and run.scores["b"]["food"] == 0.95
    with pytest.raises(JevError):
        score_items(fake("gemini", lambda *_: None), ITEMS, T)


def test_limits_and_bad_input():
    calls = []
    with pytest.raises(BudgetExceeded):
        score_items(fake("gemini", by_word, calls), ITEMS, T, max_usd=0.0000001)
    assert calls == []
    with pytest.raises(ValueError, match="nope"):
        score_items(fake("gemini", by_word), ITEMS, T, shortlist={"a": ["nope"]})
    with pytest.raises(ValueError, match="kind"):
        score_items(fake("gemini", by_word), ITEMS, T, kind="maybe")
    assert score_items(fake("gemini", by_word), [], T).scores == {}


def test_an_item_with_a_refused_question_is_asked_again_and_not_called_unplaced():
    def refuses_mcp(name, q, shared):
        return None if "MCP" in q["instructions"] else {"type": "noul", "noul": 0.95 if "Food" in q["instructions"] and "food" in shared else 0.05}

    run = score_items(fake("gemini", refuses_mcp), ITEMS[:2], T, shortlist={"a": ["mcp", "food"], "b": ["mcp", "food"]})
    assert run.failed_ids == ["a", "b"] and run.classification_hashes == {}
    out = assign(run.scores, T, classification_hashes=run.classification_hashes)
    assert out["a"].derived_disposition == "unscored" and out["b"].derived_disposition == "placed" and out["b"].evaluated_hash is None
