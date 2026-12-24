import numpy as np
import pytest

from constella.core.discover import cards, grep, near_dupes, render_cards, semantic, similar, stats, terms
from constella.core.groups import group
from constella.core.models import Item

from .corpus import TOPICS, corpus
from .trees import cat, taxonomy

ITEMS, VECTORS = corpus()
IDS = [i.id for i in ITEMS]
GROUPS = group(VECTORS, IDS, k=5)


def topic_of(g):
    return g.ids[0].split("-")[0]


def test_terms_name_each_group():
    found = terms(ITEMS, GROUPS, n=6)
    for g in GROUPS:
        assert topic_of(g) in found[g.id]
        assert not set(found[g.id]) & (set(TOPICS) - {topic_of(g)})
        assert "note" not in found[g.id][:3]  # a word every group uses is not distinctive


def test_terms_of_nothing():
    assert terms([Item("a", "")], group(VECTORS[:1], ["a"])) == {0: []}


def test_cards_hold_what_a_reader_needs():
    criteria = taxonomy().add(cat("bread", "Bread")).to_criteria("categories")
    vectors = np.zeros((len(criteria), 24), dtype=np.float32)
    vectors[:, 23] = 1
    vectors[-1] = np.eye(5, 24)[0]
    made = cards(ITEMS, GROUPS, fields=("author", "domain"), criteria=criteria, criterion_vectors=vectors)
    card = next(c for c in made if c.typical[0].id.startswith("bread"))
    assert card.size == 12 and 0.9 < card.cohesion <= 1 and len(card.nearest) == 2
    assert card.closest_category[0] == "Bread" and card.closest_category[1] > 0.9
    assert card.top_meta["domain"][0] == ("bread.example", 11)
    line = card.typical[0].line
    assert line.startswith("[author") and "|bread.example] Bread" in line and "\n" not in line


def test_rendering_stays_under_the_budget_and_says_what_it_left_out():
    made = cards(ITEMS, GROUPS, fields=("author",))
    full = render_cards(made)
    assert full.startswith("60 items in 5 groups") and "typical:" in full and "edge:" in full and "not shown" not in full
    small = render_cards(made, max_tokens=150)
    assert len(small) / 4 <= 150 and small.count("typical:") < full.count("typical:")
    tiny = render_cards(made, max_tokens=60)
    assert len(tiny) / 4 <= 60 and "smaller groups not shown" in tiny


def test_sensitive_text_appears_nowhere():
    out = [render_cards(cards(ITEMS, GROUPS, fields=("author", "domain"), n_typical=20, n_edge=20)), str(terms(ITEMS, GROUPS, n=500)),
           str(grep(ITEMS, "zanzibar")), str(stats(ITEMS, "author")), str(stats(ITEMS, "domain")), str(near_dupes([*ITEMS, Item("copy", ITEMS[0].text)]))]
    for text in out:
        assert "zanzibar" not in text and "mallory" not in text and "secret" not in text
    assert [h.id for h in grep(ITEMS, "zanzibar")] == ["bread-0"]  # found, with nothing quoted


def test_grep():
    hits = grep(ITEMS, "POSTGRES INDEX")
    assert [h.id for h in hits] == ["databases-0", "databases-4", "databases-8"] and "postgres index" in hits[0].snippet
    assert grep(ITEMS, "log.*databases") == []  # literal unless asked
    assert len(grep(ITEMS, r"log.*databases", regex=True)) == 3
    assert len(grep(ITEMS, "note", limit=4)) == 4
    long = grep([Item("x", "a " * 500 + "needle" + " b" * 500)], "needle")[0].snippet
    assert "needle" in long and len(long) < 200


def test_semantic_and_similar():
    hits = semantic(np.eye(5, 24, dtype=np.float32)[3], VECTORS, IDS, k=12)
    assert {i.split("-")[0] for i, _ in hits} == {"chess"} and hits == sorted(hits, key=lambda h: -h[1])
    near = similar("sailing-3", VECTORS, IDS, k=5)
    assert len(near) == 5 and "sailing-3" not in dict(near) and all(i.startswith("sailing") for i, _ in near)
    with pytest.raises(ValueError, match="nope"):
        similar("nope", VECTORS, IDS)


def test_stats():
    s = stats(ITEMS, "domain", top=2)
    assert s["items"] == 60 and s["distinct"] == 5 and s["missing"] == 0 and s["sensitive"] == 1
    assert s["top"] == [("chess.example", 12), ("databases.example", 12)]
    tagged = [Item("a", "", meta={"tags": ["x", "y"]}), Item("b", "", meta={"tags": ["x"]}), Item("c", "", entity_key="k")]
    assert stats(tagged, "tags")["top"] == [("x", 2), ("y", 1)] and stats(tagged, "tags")["missing"] == 1
    assert stats(tagged, "entity_key")["top"] == [("k", 1)]


def test_near_dupes():
    items = [Item("a", "Same  text"), Item("b", "same text"), Item("c", "other", entity_key="k"), Item("d", "thing", entity_key="k"),
             Item("e", "one wording"), Item("f", "another wording"), Item("g", "far"), Item("h", ""), Item("i", "")]
    v = np.eye(9, dtype=np.float32)
    v[5] = v[4] + 0.1 * v[8]
    v[1] = v[0]
    found = {(d.reason, d.ids): d.similarity for d in near_dupes(items, v)}
    assert set(found) == {("entity_key", ("c", "d")), ("text", ("a", "b")), ("vector", ("e", "f"))}  # empty texts are not duplicates
    assert found["vector", ("e", "f")] == pytest.approx(0.995, abs=1e-3)
    assert near_dupes(items, v, threshold=0.999)[-1].reason != "vector"


def test_near_dupes_across_blocks_match_a_full_comparison():
    rng = np.random.default_rng(0)
    v = rng.standard_normal((500, 6)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    items = [Item(str(n), f"text {n}") for n in range(500)]
    sims = v @ v.T
    expected = {(str(a), str(b)) for a in range(500) for b in range(a + 1, 500) if sims[a, b] >= 0.97}
    assert expected and {d.ids for d in near_dupes(items, v, block=64)} == expected
    with pytest.warns(UserWarning, match="more than 10"):
        assert len(near_dupes(items, v, threshold=0.5, limit=10)) == 10


def test_one_group_is_described_by_its_commonest_words():
    chess = [i for i in ITEMS if i.id.startswith("chess")]
    assert terms(chess, group(VECTORS[36:48], [i.id for i in chess], k=1))[0][0] == "chess"


def test_grep_with_a_limit_of_nothing():
    assert grep([Item("a", "bees")], "bees", limit=0) == [] and len(grep([Item("a", "bees")], "bees", limit=1)) == 1
