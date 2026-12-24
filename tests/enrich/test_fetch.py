import asyncio
import gzip
import json
import zlib

import pytest

from constella.enrich import fetch
from constella.enrich.fetch import fetch_many, site_of
from constella.enrich.net import PinnedTransport

from .fakenet import FakeNet

HTML = {"content-type": "text/html; charset=utf-8"}


def html(title, description="About it."):
    return f'<title>{title}</title><meta name="description" content="{description}">'.encode()


def run(net, urls, **kw):
    urls = [urls] if isinstance(urls, str) else urls
    return asyncio.run(fetch_many(urls, transport=PinnedTransport(resolve=net.resolve, backend=net), clock=lambda: net.now, sleep=net.sleep, **kw))


@pytest.fixture(autouse=True)
def no_token(monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)


def redirect(to, status=302):
    return status, {"location": to}, b""


def test_a_page():
    net = FakeNet(pages={"example.com/a": (200, HTML, html("Bees", "All about bees."))})
    (m,) = run(net, "http://example.com/a#part")
    assert (m.status, m.title, m.description, m.final_url) == ("ok", "Bees", "All about bees.", "https://example.com/a")
    assert m.url == "http://example.com/a#part" and m.evidence_line() == "Link: Bees. All about bees"
    assert net.connects == [("93.184.216.34", 443)]  # http is never spoken


def test_a_name_that_turns_private_between_hops_is_refused():
    net = FakeNet({"evil.test": [["93.184.216.34"], ["169.254.169.254"]]}, {"evil.test/": redirect("https://evil.test/next"), "evil.test/next": (200, HTML, html("Secrets"))})
    (m,) = run(net, "https://evil.test/")
    assert m.status == "unsafe" and m.title is None
    assert net.connects == [("93.184.216.34", 443)]  # the second answer was offered and never connected to


@pytest.mark.parametrize("target", ["https://internal.test/", "http://127.0.0.1/", "https://[::1]/", "https://user:pw@example.com/", "ftp://example.com/x",
                                    "https://example.com:8443/", "file:///etc/passwd", "//internal.test/x"])
def test_redirects_are_checked_like_first_requests(target):
    net = FakeNet({"internal.test": [["10.0.0.5"]], "127.0.0.1": [["127.0.0.1"]], "::1": [["::1"]]}, {"example.com/": redirect(target)})
    assert run(net, "https://example.com/")[0].status == "unsafe"
    assert len(net.connects) == 1


def test_a_redirect_to_plain_http_is_followed_over_https():
    net = FakeNet(pages={"a.test/": redirect("http://b.test/x"), "b.test/x": (200, HTML, html("B"))})
    assert run(net, "https://a.test/")[0].final_url == "https://b.test/x"
    assert {c[1] for c in net.connects} == {443}


def test_redirect_loops_end():
    net = FakeNet(pages={"a.test/": redirect("/")})
    (m,) = run(net, "https://a.test/")
    assert m.status == "http_error" and len(net.requests) == 6


def test_the_host_application_decides_about_every_hop():
    net = FakeNet(pages={"a.test/": redirect("https://b.test/"), "b.test/": (200, HTML, html("B"))})
    asked = []
    (m,) = run(net, "https://a.test/", allow=lambda url: asked.append(url) or "b.test" not in url)
    assert m.status == "unsafe" and asked[-1] == "https://b.test/" and len(net.connects) == 1
    # a site reader's detour through an API does not hide the link itself
    assert run(net, "https://youtu.be/abc", allow=lambda url: "youtu.be" not in url)[0].status == "unsafe"


@pytest.mark.parametrize("reply, status", [
    ((404, HTML, b"x"), "http_error"), ((403, HTML, b"x"), "blocked"), ((200, {"content-type": "application/pdf"}, b"%PDF"), "not_html"),
    ((200, HTML, b"<body>nothing"), "empty"), ((200, HTML, html("Just a moment...")), "blocked"), ((200, {**HTML, "content-encoding": "br"}, b"x"), "error"),
    ((200, {**HTML, "content-encoding": "gzip, gzip"}, b"x"), "error"), ((200, {**HTML, "content-encoding": "gzip"}, b"not gzip"), "error"),
])
def test_statuses(reply, status):
    assert run(FakeNet(pages={"a.test/": reply}), "https://a.test/")[0].status == status


def test_nothing_raises_for_a_bad_url():
    assert [m.status for m in run(FakeNet({"gone.test": [[]]}), ["", "not a url", "https://gone.test/", "javascript:1"])] == ["unsafe", "unsafe", "error", "unsafe"]


def test_an_endless_page_is_cut_and_still_read():
    sent = []

    def endless():
        yield html("Endless")
        while True:
            sent.append(1)
            yield b"x" * 65536

    (m,) = run(FakeNet(pages={"a.test/": (200, HTML, endless())}), "https://a.test/")
    assert m.title == "Endless" and len(sent) <= 17


def test_a_compressed_bomb_stops_at_the_limit(monkeypatch):
    bomb = gzip.compress(html("Bomb") + b"\0" * 200_000_000, 9)
    produced = []
    real = zlib.decompressobj

    class Spy:
        def __init__(self, bits):
            self.z = real(bits)

        def decompress(self, data, limit):
            assert limit > 0
            produced.append(len(out := self.z.decompress(data, limit)))
            return out

        eof = property(lambda self: self.z.eof)

    monkeypatch.setattr(fetch.zlib, "decompressobj", Spy)
    (m,) = run(FakeNet(pages={"a.test/": (200, {**HTML, "content-encoding": "gzip"}, bomb)}), "https://a.test/")
    assert m.title == "Bomb" and sum(produced) <= fetch.MAX_BYTES


def test_a_slow_page_times_out(monkeypatch):
    monkeypatch.setattr(fetch, "TIMEOUT_S", 0.05)
    net = FakeNet(pages={"a.test/": (200, HTML, b"")})

    async def stuck(host, port):
        await asyncio.sleep(5)

    net.resolve = stuck
    assert run(net, "https://a.test/")[0].status == "timeout"


def test_sites_run_together_and_each_waits_its_turn():
    urls = [f"https://{host}/{n}" for n in range(3) for host in ("a.test", "www.b.test", "c.test")]
    net = FakeNet(pages={u.removeprefix("https://"): (200, HTML, html(u)) for u in urls})
    found = run(net, urls)
    assert [m.title for m in found] == urls  # in the order given
    starts = {}
    for r in net.requests:
        starts.setdefault(r["host"], []).append(r["at"])
    for times in starts.values():
        assert len(times) == 3 and all(b - a >= 1 for a, b in zip(times, times[1:]))
    assert net.now == 2  # one after another would take 8 s


def test_one_site_across_names():
    assert site_of("www.example.com") == site_of("docs.example.com") == "example.com"
    assert site_of("a.substack.com") != site_of("b.substack.com") and site_of("x.co.uk") != site_of("y.co.uk")


def test_a_url_given_twice_is_fetched_once():
    net = FakeNet(pages={"a.test/": (200, HTML, html("A"))})
    assert [m.title for m in run(net, ["https://a.test/"] * 3)] == ["A"] * 3 and len(net.requests) == 1


REPO = {"full_name": "o/r", "description": "A tool.", "topics": ["cli", "bees"], "language": "Rust"}


def api(data, status=200):
    return status, {"content-type": "application/json"}, json.dumps(data).encode()


def test_github_repositories_come_from_the_api():
    net = FakeNet(pages={"api.github.com/repos/o/r": api(REPO)})
    (m,) = run(net, "https://github.com/o/r/tree/main/src", github_token="t0ken")
    assert (m.title, m.description) == ("GitHub repository o/r", "A tool. Topics: cli, bees. Language: Rust")
    assert net.requests[0]["headers"]["authorization"] == "Bearer t0ken"


@pytest.mark.parametrize("to", ["https://api.github.com/repositories/1", "https://evil.test/steal"])
def test_the_github_token_is_never_sent_after_a_redirect(to):
    net = FakeNet(pages={"api.github.com/repos/o/r": redirect(to, 301), "api.github.com/repositories/1": api(REPO), "evil.test/steal": api(REPO)})
    run(net, "https://github.com/o/r", github_token="t0ken")
    assert [("authorization" in r["headers"]) for r in net.requests] == [True, False]


def test_the_github_token_goes_nowhere_else():
    net = FakeNet(pages={"github.com/o/r/issues/1": (200, HTML, html("Issue")), "github.com/topics/bees": (200, HTML, html("Topic")), "api.github.com/repos/o/gone": api({}, 404),
                         "github.com/o/gone": (200, HTML, html("Web page")), "example.com/": (200, HTML, html("Ex")), "api.github.com.evil.test/repos/o/r": (200, HTML, html("Evil"))})
    urls = ["https://github.com/o/r/issues/1", "https://github.com/topics/bees", "https://github.com/o/gone", "https://example.com/", "https://api.github.com.evil.test/repos/o/r"]
    assert [m.title for m in run(net, urls, github_token="t0ken")] == ["Issue", "Topic", "Web page", "Ex", "Evil"]
    assert {r["host"] for r in net.requests if "authorization" in r["headers"]} == {"api.github.com"}


def test_youtube_and_arxiv():
    video = "www.youtube.com/oembed?format=json&url=https%3A%2F%2Fyoutu.be%2Fabc"
    net = FakeNet(pages={video: api({"title": "Bees!", "author_name": "Ann"}), "arxiv.org/abs/2401.00001v2": (200, HTML, html("[2401.00001] Bees", "We study bees."))})
    a, b, c = run(net, ["https://youtu.be/abc", "https://arxiv.org/pdf/2401.00001v2.pdf", "https://www.youtube.com/watch?v=gone"])
    assert (a.title, a.description) == ("Bees!", "YouTube video by Ann")
    assert b.title == "[2401.00001] Bees" and b.final_url == "https://arxiv.org/abs/2401.00001v2"
    assert c.status == "http_error"


def test_a_page_built_by_script_that_only_says_the_sites_name_is_empty():
    net = FakeNet(pages={"acme.test/post/1": (200, HTML, b"<title>Acme</title>"), "acme.test/about": (200, HTML, html("Acme", "Tools for bees."))})
    thin, about = run(net, ["https://acme.test/post/1", "https://acme.test/about"])
    assert (thin.status, thin.title, thin.evidence_line()) == ("empty", None, None)
    assert (about.status, about.title) == ("ok", "Acme")


def test_a_github_page_is_read_when_the_api_is_no_use():
    web = {"github.com/o/r": (200, HTML, html("o/r: bees"))}
    for reply in (api([1]), (200, HTML, b"<html>")):
        assert run(FakeNet(pages=web | {"api.github.com/repos/o/r": reply}), "https://github.com/o/r")[0].title == "o/r: bees"
    net = FakeNet(pages=web | {"api.github.com/repos/o/r": api(REPO)})
    assert run(net, "https://github.com/o/r", allow=lambda u: "api." not in u)[0].title == "o/r: bees"
    assert len(net.requests) == 1  # the refused address was never asked
