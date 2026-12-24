"""The trace page: one file with its data, style and script inside, which may load nothing from the network."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from functools import cache
from importlib.resources import files

DATA_MARK = "__TRACE_DATA__"
POLICY_MARK = "__CONTENT_SECURITY_POLICY__"


def _digest(text: str) -> str:
    return "'sha256-" + base64.b64encode(hashlib.sha256(text.encode()).digest()).decode() + "'"


@cache
def template() -> str:
    return (files("constella.trace") / "template.html").read_text(encoding="utf-8")


@cache
def policy(live: bool = False) -> str:
    """Only this page's own script and style may run, known by their hashes. The served page may also call its own server."""
    page = template()
    script = re.search(r"<script>(.*?)</script>", page, re.S)[1]
    style = re.search(r"<style>(.*?)</style>", page, re.S)[1]
    calls = "'self'" if live else "'none'"
    return f"default-src 'none'; script-src {_digest(script)}; style-src {_digest(style)}; img-src data:; connect-src {calls}; base-uri 'none'; form-action 'none'"


def render(trace: dict | None) -> str:
    """The page with this trace inside, or with None the live page, which asks its server for the trace."""
    data = json.dumps(trace, ensure_ascii=False).replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    return template().replace(POLICY_MARK, policy(live=trace is None)).replace(DATA_MARK, data)
