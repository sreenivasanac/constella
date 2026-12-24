"""Read the title and description of linked pages, at no cost: many sites at once, each one politely.

A bad page never raises; its ``LinkMeta.status`` says what happened. Which links are worth reading is the host
application's decision (``allow``).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
import zlib
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from typing import Literal
from urllib.parse import quote, urljoin

import httpx

from constella.enrich.extract import DESCRIPTION_CHARS, TITLE_CHARS, is_blocked_title, read_signals, title_and_description
from constella.enrich.net import PinnedTransport, UnsafeURL, secure_url

SITE_GAP_S = 1.0  # between two request starts on one site
SITES_AT_ONCE = 8
MAX_REDIRECTS = 5
MAX_BYTES = 1024 * 1024  # of decoded page; titles and descriptions sit at the top
TIMEOUT_S = 15.0  # for one page with its redirects, waiting for the site's turn not counted
USER_AGENT = "constella/1.0 (link preview)"

YOUTUBE_OEMBED = "https://www.youtube.com/oembed?format=json&url="  # answers where the watch page shows a consent wall
GITHUB_API_HOST = "api.github.com"
GITHUB_TOKEN_ENV = "GITHUB_TOKEN"  # optional: 5,000 requests an hour instead of 60
GITHUB_REPO = re.compile(r"/([\w.-]+)/([\w.-]+?)(?:\.git)?/?(?:(?:tree|blob)/.*)?")
GITHUB_NOT_OWNERS = {"about", "apps", "collections", "contact", "events", "explore", "features", "login", "marketplace", "orgs", "pricing",
                     "search", "security", "settings", "sponsors", "topics", "trending", "users"}
# Suffixes under which each name is its own site. Missing one only makes the fetcher slower than it needs to be.
SHARED_SUFFIXES = {"co.uk", "org.uk", "ac.uk", "gov.uk", "com.au", "co.in", "org.in", "co.jp", "com.br", "co.nz", "co.za",
                   "github.io", "substack.com", "medium.com", "blogspot.com", "wordpress.com", "vercel.app", "netlify.app", "pages.dev"}

LinkStatus = Literal["ok", "empty", "blocked", "unsafe", "not_html", "http_error", "timeout", "error"]


@dataclass(frozen=True)
class LinkMeta:
    url: str  # as given
    status: LinkStatus
    title: str | None = None
    description: str | None = None
    final_url: str | None = None
    detail: str | None = None  # why it did not work, or the HTTP status

    def evidence_line(self) -> str | None:
        """One line for ``with_evidence``: "Link: title. Description"."""
        parts = [p.rstrip(". ") for p in (self.title, self.description) if p]
        return "Link: " + ". ".join(parts) if parts else None


@dataclass(frozen=True)
class Page:
    url: str
    http_status: int
    content_type: str
    body: bytes

    def text(self) -> str:
        declared = re.search(r"charset=[\"']?([\w-]+)", self.content_type) or re.search(rb"<meta[^>]{0,200}charset=[\"']?([\w-]+)", self.body[:4096], re.I)
        name = declared[1] if declared else "utf-8"
        try:
            return self.body.decode(name.decode() if isinstance(name, bytes) else name, "replace")
        except LookupError:
            return self.body.decode("utf-8", "replace")


class _Stop(Exception):
    def __init__(self, status: LinkStatus, detail: str):
        self.status, self.detail = status, detail


def site_of(host: str) -> str:
    """The part of a host name that is one site, for politeness: "www.example.com" and "docs.example.com" take turns."""
    parts = host.lower().rstrip(".").split(".")
    keep = 3 if ".".join(parts[-2:]) in SHARED_SUFFIXES else 2
    return host if re.fullmatch(r"[\d.]+|.*:.*", host) else ".".join(parts[-keep:])


class _Turns:
    """At most SITES_AT_ONCE requests in flight, and a gap between two starts on the same site."""

    def __init__(self, gap: float, at_once: int, clock: Callable[[], float], sleep: Callable[[float], Awaitable[None]]):
        self._gap, self._clock, self._sleep = gap, clock, sleep
        self._slots = asyncio.Semaphore(at_once)
        self._locks: dict[str, asyncio.Lock] = {}
        self._last: dict[str, float] = {}

    async def start(self, site: str) -> None:
        """Wait for the site's turn and a free slot. The caller must ``done()`` the slot."""
        async with self._locks.setdefault(site, asyncio.Lock()):
            if site in self._last:
                await self._sleep(max(0.0, self._last[site] + self._gap - self._clock()))
            await self._slots.acquire()  # inside the lock, so the recorded start is the real one
            self._last[site] = self._clock()

    def done(self) -> None:
        self._slots.release()


class Fetcher:
    """One session of polite, address-checked fetching. Use ``fetch_many`` unless you need to keep it open."""

    def __init__(self, *, allow: Callable[[str], bool] | None = None, github_token: str | None = None, transport: httpx.AsyncBaseTransport | None = None,
                 gap: float = SITE_GAP_S, clock=time.monotonic, sleep=asyncio.sleep):
        self._allow = allow
        self._github_token = github_token or os.environ.get(GITHUB_TOKEN_ENV)
        self._turns = _Turns(gap, SITES_AT_ONCE, clock, sleep)
        self._client = httpx.AsyncClient(
            transport=transport or PinnedTransport(), trust_env=False, follow_redirects=False,
            headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip", "Accept-Language": "en"},
        )

    async def __aenter__(self) -> Fetcher:
        return self

    async def __aexit__(self, *exc) -> None:
        await self._client.aclose()

    async def get(self, url: str, headers: dict[str, str] | None = None) -> Page:
        """Fetch one URL, checking every hop. ``headers`` go to the first request only, never to a redirect's target."""
        left = TIMEOUT_S
        for _ in range(MAX_REDIRECTS + 1):
            url = secure_url(url)
            if self._allow and not self._allow(url):
                raise _Stop("unsafe", "the host application does not allow this URL")
            await self._turns.start(site_of(httpx.URL(url).host))
            started = time.monotonic()
            try:
                async with asyncio.timeout(left):
                    async with self._client.stream("GET", url, headers=headers, timeout=left) as response:
                        if not response.has_redirect_location:
                            body = await _read(response)
                            return Page(url, response.status_code, response.headers.get("content-type", "").lower(), body)
                        url = urljoin(url, response.headers["location"])
            finally:
                self._turns.done()
            left -= time.monotonic() - started
            if left <= 0:
                raise TimeoutError
            headers = None
        raise _Stop("http_error", f"more than {MAX_REDIRECTS} redirects")

    async def link(self, url: str) -> LinkMeta:
        """What the page says about itself. Never raises for a page that cannot be read."""
        try:
            return await self._link(url)
        except UnsafeURL as ex:
            return LinkMeta(url, "unsafe", detail=str(ex))
        except _Stop as ex:
            return LinkMeta(url, ex.status, detail=ex.detail)
        except (TimeoutError, httpx.TimeoutException):
            return LinkMeta(url, "timeout")
        except (httpx.HTTPError, httpx.InvalidURL, ValueError, zlib.error) as ex:
            return LinkMeta(url, "error", detail=type(ex).__name__)

    async def _link(self, url: str) -> LinkMeta:
        safe = httpx.URL(secure_url(url))
        if self._allow and not self._allow(str(safe)):  # before a site reader turns it into another address
            raise _Stop("unsafe", "the host application does not allow this URL")
        host = safe.host.removeprefix("www.").removeprefix("m.")
        if host == "github.com":
            found = await self._github(url, safe)
            if found:
                return found
        elif host == "youtu.be" or (host == "youtube.com" and re.match(r"/(watch|shorts/|live/)", safe.path)):
            return await self._youtube(url, safe)
        elif host == "arxiv.org" and safe.path.startswith("/pdf/"):  # a PDF has no head; its abstract page does
            safe = safe.copy_with(path=safe.path.replace("/pdf/", "/abs/", 1).removesuffix(".pdf"))
        page = await self.get(str(safe))
        _check_status(page)
        if "html" not in page.content_type:
            raise _Stop("not_html", page.content_type[:80] or "no content type")
        title, description = title_and_description(await asyncio.to_thread(read_signals, page.text()))
        if is_blocked_title(title):
            raise _Stop("blocked", "a sign-in wall, a bot check or an error page")
        if title and not description and title.casefold() == host.split(".")[0]:  # "X" for x.com: the page was built by script and says nothing
            title = None
        return LinkMeta(url, "ok" if title or description else "empty", title, description, page.url)

    async def _youtube(self, url: str, safe: httpx.URL) -> LinkMeta:
        page = await self.get(YOUTUBE_OEMBED + quote(str(safe), safe=""))
        _check_status(page)
        data = _json_object(page)
        author = data.get("author_name")
        return LinkMeta(url, "ok" if data.get("title") else "empty", _cut(data.get("title"), TITLE_CHARS), _cut(f"YouTube video by {author}" if author else None, DESCRIPTION_CHARS), str(safe))

    async def _github(self, url: str, safe: httpx.URL) -> LinkMeta | None:
        """A repository's own description, topics and language. None when it is not one, or the API will not say; the web page is read then."""
        repo = GITHUB_REPO.fullmatch(safe.path)
        if not repo or repo[1].lower() in GITHUB_NOT_OWNERS:
            return None
        api = f"https://{GITHUB_API_HOST}/repos/{repo[1]}/{repo[2]}"
        headers = {"Accept": "application/vnd.github+json"}
        if self._github_token and httpx.URL(api).host == GITHUB_API_HOST:
            headers["Authorization"] = f"Bearer {self._github_token}"
        try:
            page = await self.get(api, headers)
            if page.http_status != 200:
                return None
            data = _json_object(page)
        except _Stop:  # the host application refuses the API's address, or the reply is not what the API sends
            return None
        extra = [f"Topics: {', '.join(map(str, data['topics'][:10]))}" if data.get("topics") else None, f"Language: {data['language']}" if data.get("language") else None]
        text = ". ".join(p.rstrip(". ") for p in (data.get("description"), *extra) if p)
        return LinkMeta(url, "ok", _cut(f"GitHub repository {data.get('full_name') or f'{repo[1]}/{repo[2]}'}", TITLE_CHARS), _cut(text, DESCRIPTION_CHARS), str(safe))


def _cut(text, limit: int) -> str | None:
    return " ".join(text.split())[:limit] or None if isinstance(text, str) else None


def _json_object(page: Page) -> dict:
    try:
        data = json.loads(page.body)
    except (ValueError, RecursionError):
        data = None
    if not isinstance(data, dict):
        raise _Stop("error", "the reply is not a JSON object")
    return data


def _check_status(page: Page) -> None:
    if page.http_status in (401, 403, 429, 451, 503, 999):  # 999 is LinkedIn's refusal
        raise _Stop("blocked", f"HTTP {page.http_status}")
    if page.http_status != 200:
        raise _Stop("http_error", f"HTTP {page.http_status}")


async def _read(response: httpx.Response) -> bytes:
    """At most MAX_BYTES of decoded body. Decoded here because httpx would unpack a whole compressed chunk, and
    stacked encodings, before we could stop it."""
    encoding = response.headers.get("content-encoding", "identity").strip().lower()
    if encoding not in ("identity", "gzip", ""):
        raise _Stop("error", "an encoding we did not ask for")
    unzip = zlib.decompressobj(31) if encoding == "gzip" else None
    body = bytearray()
    async for chunk in response.aiter_raw():
        body += unzip.decompress(chunk, MAX_BYTES - len(body)) if unzip else chunk
        if len(body) >= MAX_BYTES or (unzip and unzip.eof):
            break
    return bytes(body[:MAX_BYTES])


async def fetch_many(urls: Iterable[str], *, allow: Callable[[str], bool] | None = None, github_token: str | None = None, **session) -> list[LinkMeta]:
    """Title and description of every URL, in the order given. A URL given twice is fetched once.

    ``allow(url)`` is asked about every hop, redirects included. ``github_token`` (or GITHUB_TOKEN) is sent only
    to https://api.github.com, and never after a redirect.
    """
    urls = list(urls)
    async with Fetcher(allow=allow, github_token=github_token, **session) as fetcher:
        unique = list(dict.fromkeys(urls))
        found = dict(zip(unique, await asyncio.gather(*(fetcher.link(u) for u in unique))))
    return [found[u] for u in urls]
