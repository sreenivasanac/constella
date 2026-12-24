"""What may be written to a trace. Numbers pass; text passes only under a known key and only when it looks like a name."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping

REASON_CHARS = 300
MAX_REASON_INPUT = 2000  # what is searched for private text; the patterns are slow on a pasted page
MAX_IDS = 50
MAX_ENTRIES = 50  # entries of one mapping or list
MAX_DEPTH = 3
# Settings whose values describe the run and not the items. Every other string becomes its length and a short hash.
KEPT_KEYS = {
    "provider", "model", "layout", "scope", "status", "kind", "action", "by", "method", "level", "group", "embed_provider", "embed_model",
    "taxonomy_version", "version", "decider", "unit", "sort", "role",
}
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._/+@-]{0,79}")  # what a model, a provider or a scope is called
KEY = re.compile(r"[a-z][a-z0-9_]{0,40}")

LINK = re.compile(r"\b[a-z][a-z0-9+.-]*://\S+|\bwww\.\S+|(?:[\w.+:-]+@)?\b(?:[a-z0-9-]+\.)+[a-z]{2,}(?::\d+)?/\S*", re.I)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
SECRET = re.compile(
    r"-----BEGIN[\s\S]*|\b(?:bearer|basic)\s+[\w.~+/=-]{8,}"
    r"|\b[\w-]*(?:key|token|secret|password|passwd|pwd)\b[\"']?\s*(?:[:=]|\bis\b)\s*[\"']?[^\s\"',;]+"
    r"|(?-i:\b(?:(?:sk|pk|rk|hf|glpat|xox[abprs])[-_]|(?:gh[pousr]|github_pat)_|AIza|AKIA|ASIA|eyJ)[\w.-]{12,})"
    r"|(?=[\w+/=-]*\d)(?=[\w+/=-]*[A-Za-z])[\w+/=-]{32,}", re.I)


def has_private_shape(text: str) -> bool:
    return bool(LINK.search(text) or EMAIL.search(text) or SECRET.search(text))


def redact_reason(text: str) -> str:
    """One line of at most 300 characters. The replacements come first, so a cut cannot leave half a secret behind."""
    text = str(text)
    long = len(text) > MAX_REASON_INPUT
    if long:  # up to the last whole word, so that no half of a secret escapes the patterns
        text = text[: next((n for n in range(MAX_REASON_INPUT, 0, -1) if text[n - 1].isspace()), 0)]
    text = " ".join(text.split())
    for pattern, stand_in in ((LINK, "[link]"), (SECRET, "[secret]"), (EMAIL, "[email]")):
        text = pattern.sub(stand_in, text)
    return text if len(text) <= REASON_CHARS and not long else text[: REASON_CHARS - 1].rstrip() + "…"


class Redactor:
    """Hashes are salted for each writer, so a short private string cannot be guessed back from the file."""

    def __init__(self, salt: bytes):
        self._salt = salt

    def hash(self, text: str) -> str:
        return hashlib.sha256(self._salt + text.encode("utf-8", "surrogatepass")).hexdigest()[:10]

    def value(self, value, key: str = "", depth: int = 0):
        if value is None or isinstance(value, (bool, int)):
            return value
        if isinstance(value, float):
            return value if math.isfinite(value) else str(value)
        if isinstance(value, str):
            if key in KEPT_KEYS and NAME.fullmatch(value) and not has_private_shape(value):
                return value
            return {"chars": len(value), "hash": self.hash(value)}
        if hasattr(value, "item") and getattr(value, "ndim", None) == 0:  # a numpy number
            return self.value(value.item(), key, depth)
        if depth < MAX_DEPTH and isinstance(value, Mapping):
            return self.mapping(value, depth + 1)
        if depth < MAX_DEPTH and isinstance(value, (list, tuple, set, frozenset)):
            shown = [self.value(v, key, depth + 1) for v in list(value)[:MAX_ENTRIES]]
            return shown if len(value) <= MAX_ENTRIES else {"first": shown, "total": len(value)}
        return {"type": type(value).__name__}

    def mapping(self, values: Mapping, depth: int = 0) -> dict:
        out = {}
        for key, value in list(values.items())[:MAX_ENTRIES]:
            key = str(key)
            name = key if KEY.fullmatch(key) and not has_private_shape(key) else f"key_{self.hash(key)}"
            out[name] = self.value(value, name, depth)
        return out

    def item_id(self, item_id) -> str:
        text = str(item_id)
        return text if re.fullmatch(r"[\w.:#-]{1,80}", text) and not has_private_shape(text) else f"id_{self.hash(text)}"
