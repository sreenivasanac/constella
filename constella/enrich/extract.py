"""What a web page says about itself: the candidate titles and descriptions in its HTML, and which to trust first."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from html import unescape

TITLE_CHARS = 300
DESCRIPTION_CHARS = 500
MIN_PARAGRAPH_CHARS = 40  # shorter ones are bylines, dates and cookie buttons

# Set by the experiment in agentic_development_docs/experiments/phase1a_dom_extraction.md.
TITLE_ORDER = ("title", "og_title", "twitter_title", "jsonld_title", "h1")
DESCRIPTION_ORDER = ("og_description", "meta_description", "twitter_description", "jsonld_description", "first_p")

# What a bot check, an error page or a sign-in wall calls itself. Not the page's title.
BLOCKED_TITLE = re.compile(
    r"\s*(client challenge|just a moment|attention required|access denied|are you a robot|security check|before you continue|redirecting"
    r"|page not found|not found$|[45]\d\d\s*($|[-|:–—]|not found|forbidden|error|page)"  # "404 Media" is a real site
    r"|(sign in|log in|login)\s*($|[-|:–—]|to |or |with ))", re.I)

META = {
    "description": "meta_description", "og:title": "og_title", "og:description": "og_description", "og:site_name": "site_name",
    "twitter:title": "twitter_title", "twitter:description": "twitter_description",
}
SKIP_INSIDE = {"template", "svg", "nav", "header", "footer", "aside", "form"}
MAX_NESTING = 50
RAW_TEXT = {"script", "style", "title", "textarea", "noscript"}  # their content is text up to the closing tag, whatever it looks like
TAG_NAME = re.compile(r"/?[a-zA-Z][^\s/>]*")
ATTRIBUTE = re.compile(r"""([^\s=/>"']+)\s*(?:=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+)))?""")
MAX_TAG_CHARS = 20_000
MAX_QUOTED_CLOSERS = 20  # how many ">" inside quoted attribute values one tag may hold


@dataclass
class PageSignals:
    title: str | None = None
    og_title: str | None = None
    twitter_title: str | None = None
    jsonld_title: str | None = None
    h1: str | None = None
    meta_description: str | None = None
    og_description: str | None = None
    twitter_description: str | None = None
    jsonld_description: str | None = None
    first_p: str | None = None
    site_name: str | None = None

    def first(self, order: tuple[str, ...]) -> str | None:
        return next((value for name in order if (value := getattr(self, name))), None)


def _clean(text, limit: int) -> str | None:
    return " ".join(text.split())[:limit].strip() or None if isinstance(text, str) else None


def _tokens(html: str) -> Iterator[tuple[str, str, str]]:
    """("tag", name, attributes), ("end", name, "") and ("text", "", text), in order.

    Python's HTMLParser takes minutes on a hostile megabyte such as "<a <a <a ...", so this reads the few things we
    need itself. Every step moves forward past what it has looked at, and an unclosed construct ends the page.
    """
    at = 0
    while True:
        start = html.find("<", at)
        if start < 0:
            yield "text", "", html[at:]
            return
        if start > at:
            yield "text", "", html[at:start]
        if html.startswith("<!--", start):
            end = html.find("-->", start + 4)
            if end < 0:
                return
            at = end + 3
            continue
        name = TAG_NAME.match(html, start + 1, start + 100)
        if not name and html[start + 1 : start + 2] not in ("!", "?", "/"):
            yield "text", "", "<"  # a bare less-than sign
            at = start + 1
            continue
        first = end = html.find(">", start)
        if end < 0:
            return
        for _ in range(MAX_QUOTED_CLOSERS):  # content="a > b": the tag ends at the first ">" outside quotes
            if not name or end - start > MAX_TAG_CHARS or re.search(r"""=\s*(?:"[^"]*|'[^']*)\Z""", re.sub(r"""=\s*(?:"[^"]*"|'[^']*')""", "", html[start:end])) is None:
                break
            end = html.find(">", end + 1)
            if end < 0:
                break
        else:
            end = first
        end = first if end < 0 else end
        at = end + 1
        if not name:
            continue
        tag = name.group().lower()
        if tag.startswith("/"):
            yield "end", tag[1:], ""
            continue
        yield "tag", tag, html[name.end() : min(end, name.end() + MAX_TAG_CHARS)]
        if tag in RAW_TEXT:
            close = re.compile(rf"</{tag}(?=[\s/>])", re.I).search(html, at)
            yield "text", "", html[at : close.start() if close else len(html)]
            if not close:
                return
            at = close.start()


def _attributes(text: str) -> dict[str, str]:
    found: dict[str, str] = {}
    for m in ATTRIBUTE.finditer(text):
        found.setdefault(m[1].lower(), unescape(m[2] or m[3] or m[4] or ""))
    return found


def read_signals(html: str) -> PageSignals:
    """Every candidate title and description in the page. Broken markup gives what could be read."""
    found, jsonld = PageSignals(), []
    reading: str | None = None  # the signal whose text is being collected
    text: list[str] = []
    inside: list[str] = []  # open elements whose paragraphs are not the article's

    def finish():
        nonlocal reading
        joined = "".join(text)
        if reading == "jsonld":
            jsonld.append(joined)
        elif reading:
            value = _clean(unescape(joined), DESCRIPTION_CHARS)
            if value and not getattr(found, reading) and (reading != "first_p" or len(value) >= MIN_PARAGRAPH_CHARS):
                setattr(found, reading, value)
        reading = None
        text.clear()

    for kind, tag, value in _tokens(html):
        if kind == "text":
            if reading:
                text.append(value)
        elif kind == "end":
            if reading and tag == {"jsonld": "script", "first_p": "p"}.get(reading, reading):
                finish()
            elif tag in inside:
                del inside[len(inside) - 1 - inside[::-1].index(tag) :]  # an unclosed inner element ends with its parent
        elif tag == "meta":
            attributes = _attributes(value)
            name = META.get((attributes.get("property") or attributes.get("name") or "").strip().lower())
            if name and not getattr(found, name):  # the first of a kind wins
                setattr(found, name, _clean(attributes.get("content"), DESCRIPTION_CHARS))
        elif tag == "script":
            finish()
            if "ld+json" in _attributes(value).get("type", "").lower():
                reading = "jsonld"
        elif tag == "title" and not found.title and "svg" not in inside:
            finish()
            reading = "title"
        elif tag == "h1" and not found.h1:  # often inside <header>, so it is read there too
            finish()
            reading = "h1"
        elif tag == "p" and not found.first_p and not inside:
            finish()
            reading = "first_p"
        elif tag in SKIP_INSIDE and len(inside) < MAX_NESTING:
            inside.append(tag)
        elif tag in RAW_TEXT and reading:  # style or noscript inside a paragraph: its text is not the paragraph's
            finish()
    finish()
    found.jsonld_title, found.jsonld_description = _jsonld(jsonld)
    return found


def _jsonld(blocks: list[str]) -> tuple[str | None, str | None]:
    """Headline and description of the page's main entity. Organisation and breadcrumb entries describe the site, not the page."""
    title = description = None
    for block in blocks:
        try:
            queue = [json.loads(block)]
        except (ValueError, RecursionError):
            continue
        seen = 0
        while queue and seen < 200:
            seen += 1
            node = queue.pop(0)
            if isinstance(node, list):
                queue += node
            elif isinstance(node, dict):
                queue += [node[k] for k in ("@graph", "mainEntity") if k in node]
                kinds = str(node.get("@type", ""))
                if not re.search(r"Organization|BreadcrumbList|WebSite|Person|ImageObject|ListItem|SearchAction", kinds):
                    title = title or _clean(node.get("headline") or node.get("name"), TITLE_CHARS)
                    description = description or _clean(node.get("description"), DESCRIPTION_CHARS)
    return title, description


def title_and_description(signals: PageSignals) -> tuple[str | None, str | None]:
    """The best title and description. A description that only repeats the title is passed over for the next one."""
    title = _clean(signals.first(TITLE_ORDER), TITLE_CHARS)
    same = lambda text: title and text.casefold().rstrip(". ") == title.casefold().rstrip(". ")  # noqa: E731
    description = next((v for name in DESCRIPTION_ORDER if (v := getattr(signals, name)) and not same(v)), None)
    return title, description


def is_blocked_title(title: str | None) -> bool:
    return bool(title and BLOCKED_TITLE.match(title))
