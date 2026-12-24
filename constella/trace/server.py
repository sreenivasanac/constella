"""The live view: the trace page on 127.0.0.1, asking for the log again every two seconds."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from constella.trace.html import policy, render
from constella.trace.writer import LOG_NAME, read_trace, run_folder

HOST = "127.0.0.1"
DEFAULT_PORT = 8765


def make_server(root, run_id: str, port: int = DEFAULT_PORT) -> ThreadingHTTPServer:
    """A server for one run, not yet started. Port 0 picks a free one."""
    log = run_folder(root, run_id) / LOG_NAME
    if not log.exists():
        raise FileNotFoundError(f"no trace at {log}")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            # A web page elsewhere can point its own domain at 127.0.0.1; its requests then carry that domain here.
            if self.headers.get("Host") not in {f"{name}:{self.server.server_port}" for name in (HOST, "localhost")}:
                return self._send(403, "text/plain", "This server only answers to its own address.\n")
            if self.path == "/":
                return self._send(200, "text/html", render(None))
            if self.path == "/trace.json":
                return self._send(200, "application/json", json.dumps(read_trace(log), ensure_ascii=False))
            self._send(404, "text/plain", "Not found\n")

        def _send(self, status: int, kind: str, text: str) -> None:
            body = text.encode("utf-8")
            self.send_response(status)
            for name, value in (("Content-Type", f"{kind}; charset=utf-8"), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"),
                                ("X-Content-Type-Options", "nosniff"), ("Referrer-Policy", "no-referrer"), ("Cross-Origin-Resource-Policy", "same-origin"),
                                ("Content-Security-Policy", policy(live=True) + "; frame-ancestors 'none'")):
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):  # a line every two seconds would bury the address
            pass

    return ThreadingHTTPServer((HOST, port), Handler)


def serve(root, run_id: str, port: int = DEFAULT_PORT) -> None:
    """Serve one run's trace until interrupted."""
    server = make_server(root, run_id, port)
    print(f"http://{HOST}:{server.server_port}/  (Ctrl+C stops it)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
