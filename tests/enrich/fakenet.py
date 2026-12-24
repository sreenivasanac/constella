"""A pretend internet for the fetcher: a resolver, a socket backend and a clock. The real transport,
connection pool and HTTP parser run on top of it, so these tests cover the code that opens connections."""

import asyncio

import httpcore


class FakeStream(httpcore.AsyncNetworkStream):
    def __init__(self, net, host_ip):
        self.net, self.ip, self.sent, self.out = net, host_ip, b"", None

    async def write(self, buffer, timeout=None):
        self.sent += buffer

    async def read(self, max_bytes, timeout=None):
        if self.out is None:
            head = self.sent.decode()
            lines = head.split("\r\n")
            headers = {k.lower(): v for k, v in (line.split(": ", 1) for line in lines[1:] if ": " in line)}
            path = lines[0].split(" ")[1]
            self.net.requests.append({"ip": self.ip, "host": headers["host"], "path": path, "headers": headers, "at": self.net.now,
                                      "sni": self.sni})
            reply = self.net.pages.get(headers["host"] + path, (404, {}, b"nope"))
            self.out = self._chunks(*reply)
        try:
            return next(self.out)
        except StopIteration:
            return b""

    def _chunks(self, status, headers, body):
        lines = [f"HTTP/1.1 {status} X", "connection: close"] + [f"{k}: {v}" for k, v in headers.items()]
        yield ("\r\n".join(lines) + "\r\n\r\n").encode()
        yield from ([body] if isinstance(body, bytes) else body)

    sni = None

    async def start_tls(self, ssl_context, server_hostname=None, timeout=None):
        self.sni = server_hostname
        return self

    async def aclose(self):
        pass

    def get_extra_info(self, info):
        return None


class FakeNet(httpcore.AsyncNetworkBackend):
    """``dns`` maps a name to a list of answers; each lookup takes the next one and the last repeats."""

    def __init__(self, dns=None, pages=None):
        self.dns, self.pages = dns or {}, pages or {}
        self.lookups, self.connects, self.requests, self.now = [], [], [], 0.0
        self.sleepers = []

    async def resolve(self, host, port):
        answers = self.dns.get(host, [["93.184.216.34"]])
        addresses = answers.pop(0) if len(answers) > 1 else answers[0]
        self.lookups.append((host, list(addresses)))
        return addresses

    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        self.connects.append((host, port))
        return FakeStream(self, host)

    async def connect_unix_socket(self, path, timeout=None, socket_options=None):
        raise AssertionError("unix socket")

    async def sleep(self, seconds):
        """Virtual time: once everything else has had a chance to run, the earliest sleeper moves the clock."""
        deadline = self.now + seconds
        self.sleepers.append(deadline)
        while self.now < deadline:
            await asyncio.sleep(0.005)
            if deadline == min(self.sleepers):
                self.now = max(self.now, deadline)
        self.sleepers.remove(deadline)
