import asyncio

import httpcore
import httpx
import pytest

from constella.enrich import net
from constella.enrich.net import PinnedTransport, UnsafeURL, is_public, secure_url

from .fakenet import FakeNet


@pytest.mark.parametrize("address", [
    "127.0.0.1", "10.1.2.3", "172.16.0.1", "192.168.1.1", "169.254.169.254", "100.64.0.1", "0.0.0.0", "255.255.255.255",
    "224.0.0.1", "198.18.0.1", "192.0.2.1", "240.0.0.1",
    "::1", "::", "fe80::1", "fe80::1%en0", "fc00::1", "fd12::1", "fec0::1", "ff02::1", "2001:db8::1",
    "::ffff:127.0.0.1", "::ffff:10.0.0.1", "::127.0.0.1",  # IPv4 inside IPv6, mapped and compatible
    "64:ff9b::7f00:1", "64:ff9b::a9fe:a9fe", "64:ff9b:1::1",  # NAT64
    "2002:7f00:1::", "2002:0a00:0001::1",  # 6to4
    "2001:0:4136:e378:8000:63bf:80ff:fffe",  # Teredo carrying 127.0.0.1
    "not an address", "",
])
def test_addresses_that_are_not_public(address):
    assert not is_public(address)


@pytest.mark.parametrize("address", ["93.184.216.34", "8.8.8.8", "2606:4700:4700::1111", "::ffff:8.8.8.8", "64:ff9b::808:808"])
def test_public_addresses(address):
    assert is_public(address)


def test_urls_are_upgraded_or_refused():
    assert secure_url("http://Example.com/a?b=1") == "https://example.com/a?b=1"
    assert secure_url("https://example.com:443/") == "https://example.com/"
    for bad in ("ftp://example.com/", "file:///etc/passwd", "https://example.com:8443/", "http://example.com:8080/",
                "https://user:pw@example.com/", "https://user@example.com/", "https:///x", "javascript:alert(1)", "", "https://[bad/"):
        with pytest.raises(UnsafeURL):
            secure_url(bad)


def get(fake, url):
    async def go():
        transport = PinnedTransport(resolve=fake.resolve, backend=fake)
        async with httpx.AsyncClient(transport=transport, trust_env=False) as client:
            return await client.get(url)

    return asyncio.run(go())


def test_connects_to_the_checked_address_and_keeps_the_name():
    fake = FakeNet({"example.com": [["93.184.216.34"]]}, {"example.com/": (200, {"content-type": "text/html"}, b"hi")})
    assert get(fake, "https://example.com/").text == "hi"
    assert fake.connects == [("93.184.216.34", 443)]  # an address, never a name that would be looked up again
    assert fake.lookups == [("example.com", ["93.184.216.34"])]  # looked up exactly once
    assert fake.requests[0]["host"] == "example.com" and fake.requests[0]["sni"] == "example.com"


@pytest.mark.parametrize("answer", [["127.0.0.1"], ["93.184.216.34", "10.0.0.1"], ["::ffff:169.254.169.254"], []])
def test_one_private_answer_refuses_the_name(answer):
    fake = FakeNet({"evil.test": [answer]})
    with pytest.raises((UnsafeURL, httpx.ConnectError)):
        get(fake, "https://evil.test/")
    assert fake.connects == []


@pytest.mark.parametrize("host", ["127.0.0.1", "[::1]", "169.254.169.254"])
def test_literal_private_addresses_are_refused(host):
    async def literal(name, port):  # what getaddrinfo does with a literal
        return [name.strip("[]")]

    fake = FakeNet()
    fake.resolve = literal
    with pytest.raises(UnsafeURL):
        get(fake, f"https://{host}/")
    assert fake.connects == []


def test_falls_through_to_the_next_checked_address():
    class FirstFails(FakeNet):
        async def connect_tcp(self, host, port, **kw):
            stream = await super().connect_tcp(host, port, **kw)
            if len(self.connects) == 1:
                raise httpcore.ConnectError("refused")
            return stream

    fake = FirstFails({"example.com": [["2606:4700::1", "93.184.216.34"]]}, {"example.com/": (200, {}, b"ok")})
    assert get(fake, "https://example.com/").text == "ok"
    assert [c[0] for c in fake.connects] == ["2606:4700::1", "93.184.216.34"]


def test_two_names_on_one_address_do_not_share_a_connection():
    fake = FakeNet({"a.test": [["93.184.216.34"]], "b.test": [["93.184.216.34"]]}, {"a.test/": (200, {}, b"a"), "b.test/": (200, {}, b"b")})

    async def go():
        async with httpx.AsyncClient(transport=PinnedTransport(resolve=fake.resolve, backend=fake)) as client:
            return [(await client.get(f"https://{h}.test/")).text for h in "ab"]

    assert asyncio.run(go()) == ["a", "b"]
    assert [r["sni"] for r in fake.requests] == ["a.test", "b.test"]


def test_the_transport_owns_its_pool(monkeypatch):
    """No httpx transport is built and patched: the only pool is the one given our backend."""
    built = []
    real = httpcore.AsyncConnectionPool

    def spy(*args, **kwargs):
        built.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(net.httpcore, "AsyncConnectionPool", spy)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "__init__", lambda *a, **k: pytest.fail("httpx transport built"))
    PinnedTransport()
    assert len(built) == 1 and isinstance(built[0]["network_backend"], net.PinnedBackend) and built[0]["proxy"] is None
