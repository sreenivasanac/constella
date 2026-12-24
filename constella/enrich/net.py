"""An httpx transport that only ever connects to a public address it has just checked.

Checking a name and then letting the HTTP client look it up again leaves a gap: the second answer can be
a private address (DNS rebinding). Here one function resolves the name, checks every answer and opens the
socket to one of those answers, so there is no second lookup. The URL, the ``Host`` header, the TLS name
and the certificate check still use the name.
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
import ssl
from collections.abc import Awaitable, Callable, Sequence

import httpcore
import httpx

HTTPS_PORT = 443
MAX_CONNECTIONS = 20
ADDRESSES_TO_TRY = 3  # of a name's answers; the connect timeout applies to each

NAT64 = ipaddress.ip_network("64:ff9b::/96")
NAT64_LOCAL = ipaddress.ip_network("64:ff9b:1::/48")
IPV4_COMPATIBLE = ipaddress.ip_network("::/96")

Resolver = Callable[[str, int], Awaitable[Sequence[str]]]


class UnsafeURL(ValueError):
    """The URL, or an address its host resolves to, must not be fetched."""


def _embedded_ipv4(ip: ipaddress.IPv6Address) -> list[ipaddress.IPv4Address]:
    """The IPv4 addresses an IPv6 address stands for when it is a tunnel or translation form."""
    if ip.ipv4_mapped:
        return [ip.ipv4_mapped]
    if ip.sixtofour:
        return [ip.sixtofour]
    if ip.teredo:
        return list(ip.teredo)
    if ip in NAT64 or ip in IPV4_COMPATIBLE:
        return [ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)]
    return []


def is_public(address: str) -> bool:
    """True for an ordinary internet address. Stricter than ``ipaddress``'s ``is_global``, which accepts
    multicast and an IPv6 address that wraps a loopback IPv4 one."""
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    if ip.version == 6:
        if ip.scope_id or ip.is_site_local or ip in NAT64_LOCAL:
            return False
        inner = _embedded_ipv4(ip)
        if not all(is_public(str(v4)) for v4 in inner):
            return False
        if ip.ipv4_mapped or (inner and ip in NAT64):
            return True  # judged by the IPv4 address alone: Python versions differ on the wrapper itself
    return ip.is_global and not (ip.is_multicast or ip.is_reserved or ip.is_unspecified or ip.is_loopback
                                 or ip.is_link_local or ip.is_private)


def secure_url(url: str) -> str:
    """The URL as it will be fetched: https on port 443, no credentials. ``http`` is upgraded, never fetched."""
    try:
        parsed = httpx.URL(url)
    except (httpx.InvalidURL, TypeError, ValueError) as ex:
        raise UnsafeURL("not a valid URL") from ex
    if parsed.scheme not in ("http", "https") or not parsed.host or "%" in parsed.host:
        raise UnsafeURL("only http and https URLs with a host are fetched")
    if parsed.userinfo:
        raise UnsafeURL("a URL with credentials is not fetched")
    if parsed.port not in (None, HTTPS_PORT):  # httpx drops a scheme's own default port
        raise UnsafeURL("only the default port is fetched")
    return str(parsed.copy_with(scheme="https", port=None, fragment=None))


async def system_resolve(host: str, port: int) -> list[str]:
    infos = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return list(dict.fromkeys(str(info[4][0]) for info in infos))


class PinnedBackend(httpcore.AsyncNetworkBackend):
    """Resolve, check, connect: in one place, for every socket the pool opens."""

    def __init__(self, resolve: Resolver = system_resolve, backend: httpcore.AsyncNetworkBackend | None = None):
        self._resolve = resolve
        self._backend = backend or httpcore.AnyIOBackend()

    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        try:
            async with asyncio.timeout(timeout):
                addresses = await self._resolve(host, port)
        except TimeoutError as ex:
            raise httpcore.ConnectTimeout("name lookup timed out") from ex
        except OSError as ex:
            raise httpcore.ConnectError("name lookup failed") from ex
        if not addresses:
            raise httpcore.ConnectError("the name has no address")
        # one private answer condemns the name: a mixed answer is how a rebinding host hides
        if not all(is_public(a) for a in addresses):
            raise UnsafeURL("the host resolves to an address that is not public")
        error: Exception | None = None
        for address in addresses[:ADDRESSES_TO_TRY]:
            try:
                return await self._backend.connect_tcp(address, port, timeout=timeout, local_address=local_address,
                                                       socket_options=socket_options)
            except (httpcore.ConnectError, httpcore.ConnectTimeout) as ex:
                error = ex
        raise error

    async def connect_unix_socket(self, path, timeout=None, socket_options=None):
        raise UnsafeURL("unix sockets are not fetched")

    async def sleep(self, seconds):
        await self._backend.sleep(seconds)


def _as_httpx(ex: Exception) -> Exception:
    """httpcore's exception as httpx's of the same name, which is what httpx callers catch."""
    kind = getattr(httpx, type(ex).__name__, httpx.TransportError)
    return kind(str(ex))


HTTPCORE_ERRORS = (httpcore.TimeoutException, httpcore.NetworkError, httpcore.ProtocolError, httpcore.UnsupportedProtocol)


class _Body(httpx.AsyncByteStream):
    def __init__(self, stream):
        self._stream = stream

    async def __aiter__(self):
        try:
            async for part in self._stream:
                yield part
        except HTTPCORE_ERRORS as ex:
            raise _as_httpx(ex) from ex

    async def aclose(self):
        await self._stream.aclose()


class PinnedTransport(httpx.AsyncBaseTransport):
    """httpx.AsyncHTTPTransport takes no network backend, so this owns an httpcore pool that does."""

    def __init__(self, resolve: Resolver = system_resolve, backend: httpcore.AsyncNetworkBackend | None = None,
                 ssl_context: ssl.SSLContext | None = None):
        self._pool = httpcore.AsyncConnectionPool(
            ssl_context=ssl_context or httpx.create_ssl_context(trust_env=False),
            proxy=None,
            max_connections=MAX_CONNECTIONS,
            network_backend=PinnedBackend(resolve, backend),
        )

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        url = request.url
        try:
            response = await self._pool.handle_async_request(httpcore.Request(
                method=request.method,
                url=httpcore.URL(scheme=url.raw_scheme, host=url.raw_host, port=url.port, target=url.raw_path),
                headers=request.headers.raw,
                content=request.stream,
                extensions=request.extensions,
            ))
        except HTTPCORE_ERRORS as ex:
            raise _as_httpx(ex) from ex
        return httpx.Response(response.status, headers=response.headers, stream=_Body(response.stream), extensions=response.extensions)

    async def aclose(self) -> None:
        await self._pool.aclose()
