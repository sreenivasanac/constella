import socket

import numpy as np
import pytest
from hypothesis import settings

# Hypothesis runs few examples here so the whole suite stays quick; `--hypothesis-profile=deep` runs more.
settings.register_profile("quick", max_examples=60, deadline=None)
settings.register_profile("deep", max_examples=2000, deadline=None)
settings.load_profile("quick")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """The suite is offline: only loopback sockets may connect, and only loopback names may resolve."""
    connect, resolve = socket.socket.connect, socket.getaddrinfo

    def guarded_connect(self, address):
        if self.family != socket.AF_UNIX and address[0] not in ("127.0.0.1", "::1"):
            raise AssertionError(f"test tried to reach {address}")
        return connect(self, address)

    def guarded_resolve(host, *args, **kwargs):
        if host not in (None, "", "127.0.0.1", "::1", "localhost"):
            raise AssertionError(f"test tried to resolve {host}")
        return resolve(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_resolve)


@pytest.fixture
def blobs():
    """Three well-separated topics of 40 items each, as unit-ish float32 vectors with ids."""
    rng = np.random.default_rng(0)
    centres = np.eye(3, 16, dtype=np.float32)
    vectors = np.concatenate([c + 0.05 * rng.standard_normal((40, 16)) for c in centres]).astype(np.float32)
    return vectors, [f"i{n}" for n in range(len(vectors))]
