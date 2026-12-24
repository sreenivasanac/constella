"""The exact text a scorer or an embedder reads for an item, and the hashes that say when it changed."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import replace

from constella.core.models import Item

SCORING_CHARS = 2000  # about 500 tokens: answers match the full text; 150 tokens missed up to half the yeses (measured)
EVIDENCE_CHARS = 500  # of the 2,000: a link title and description fit, and the post's own words keep three quarters
NOTE_CHARS = 200


def _one_line(value) -> str:
    return " ".join(str(value).split())


def evidence_lines(item: Item) -> list[str]:
    """The item's evidence, one entry per line. ``meta["evidence"]`` is a string, a list, or {source: lines},
    which is what ``constella.enrich.with_evidence`` writes so that each source can be refreshed on its own."""
    held = item.meta.get("evidence") or ()
    groups = held.values() if isinstance(held, Mapping) else (held,)
    lines = [line for g in groups for line in ((g,) if isinstance(g, str) else g)]
    return [text for line in lines if (text := _one_line(line))]


def evidence_text(item: Item, limit: int = EVIDENCE_CHARS) -> str:
    """What was learned about the item after it was saved: fetched or generated lines, then the agent's note.
    A long list of lines is cut before the note is."""
    note = _one_line(item.meta.get("agent_note") or "")[: min(NOTE_CHARS, limit)]
    evidence = "\n".join(evidence_lines(item))[: max(0, limit - len(note) - bool(note))]
    return "\n".join(filter(None, (evidence, note)))


def scoring_text(item: Item, limit: int = SCORING_CHARS) -> str:
    """Title, body, then evidence, in at most ``limit`` characters. When it does not all fit the body gives way,
    so evidence is never what gets cut off."""
    own = (item.title + "\n" if item.title else "") + item.text
    evidence = evidence_text(item, min(EVIDENCE_CHARS, limit // 2))
    if not evidence:
        return own[:limit]
    own = own[: limit - len(evidence) - 1].rstrip()
    return f"{own}\n{evidence}" if own else evidence


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()[:24]


def with_hashes(item: Item) -> Item:
    """The item with both hashes computed from the text that would be sent now."""
    digest = text_hash(scoring_text(item))
    return replace(item, embedding_hash=digest, classification_hash=digest)
