"""Sensitive items may go to a service on this computer, so nothing may stand between us and it."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from constella.core.models import Item
from constella.enrich import describe
from constella.providers import Jev, Question


def serve(reply):
    """A server on this computer that counts what it is asked."""
    asked = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["content-length"]))
            asked.append(self.path)
            body = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}", asked


@pytest.mark.parametrize("name", ["HTTP_PROXY", "http_proxy", "ALL_PROXY"])
def test_a_proxy_never_sees_what_goes_to_this_computer(monkeypatch, name):
    for other in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy", "NO_PROXY", "no_proxy"):
        monkeypatch.delenv(other, raising=False)
    answer = {"answers": {"q0": {"type": "noul", "noul": 0.9}}, "choices": [{"message": {"content": '{"lines": {"1": "Fine."}}'}}]}
    proxy, proxy_url, seen = serve(answer)
    local, local_url, asked = serve(answer)
    monkeypatch.setenv(name, proxy_url)
    try:
        Jev(provider="local", url=local_url + "/decide").ask([(Question("noul", "Is it?"), 1, "my password")])
        describe([Item("s", "my password", sensitive=True)], local_url + "/v1", "m", dry_run=False)
    finally:
        for server in (proxy, local):
            server.shutdown()
            server.server_close()
    assert seen == [] and asked == ["/decide", "/v1/chat/completions"]
