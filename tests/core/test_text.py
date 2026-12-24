from hypothesis import given
from hypothesis import strategies as st

from constella.core.models import Item
from constella.core.text import evidence_text, scoring_text, with_hashes


def test_plain_items_read_as_before():
    assert scoring_text(Item("1", "my cat sleeps", title="Tabby")) == "Tabby\nmy cat sleeps"
    assert scoring_text(Item("1", "x" * 3000)) == "x" * 2000


def test_evidence_survives_a_long_body():
    item = Item("1", "b" * 5000, title="Title", meta={"evidence": ["Link: A page about bees"], "agent_note": "The author keeps bees."})
    text = scoring_text(item)
    assert len(text) == 2000 and text.startswith("Title\nbbb")
    assert text.endswith("bbb\nLink: A page about bees\nThe author keeps bees.")
    assert item.text == "b" * 5000  # nothing is cut from what is stored


def test_long_evidence_is_capped_and_the_note_stays():
    item = Item("1", "b" * 5000, meta={"evidence": ["e" * 4000], "agent_note": "note"})
    assert evidence_text(item) == "e" * 495 + "\nnote"
    assert scoring_text(item).count("b") == 2000 - 500 - 1


def test_hashes_follow_the_text():
    plain = with_hashes(Item("1", "a"))
    noted = with_hashes(Item("1", "a", meta={"agent_note": "n"}))
    assert plain.classification_hash != noted.classification_hash
    assert with_hashes(Item("2", "a", meta={"author": "x"})).classification_hash == plain.classification_hash


@given(st.text(max_size=300), st.none() | st.text(max_size=80), st.lists(st.text(max_size=400), max_size=4), st.text(max_size=300), st.integers(2, 600))
def test_never_over_the_limit(body, title, evidence, note, limit):
    item = Item("1", body, title=title, meta={"evidence": evidence, "agent_note": note})
    text = scoring_text(item, limit)
    assert len(text) <= limit
    assert evidence_text(item, min(500, limit // 2)) in text
