import base64
import hashlib
import http.client
import json
import re
import threading

import pytest

from constella.trace import RunTrace
from constella.trace.server import make_server


@pytest.fixture
def served(tmp_path):
    trace = RunTrace(tmp_path, "r")
    trace.step("score", "First")
    server = make_server(tmp_path, "r", port=0)
    thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
    thread.start()
    yield server, trace
    server.shutdown()
    server.server_close()
    trace.end()


def ask(server, path="/", method="GET", host=None):
    c = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    c.request(method, path, headers={"Host": host or f"127.0.0.1:{server.server_port}"})
    r = c.getresponse()
    return r, r.read().decode()


def test_it_listens_on_this_computer_only(served):
    assert served[0].server_address[0] == "127.0.0.1"


def test_two_routes_and_nothing_else(served):
    server, trace = served
    r, page = ask(server)
    assert r.status == 200 and 'id="data">null</script>' in page
    assert json.loads(ask(server, "/trace.json")[1])["steps"][0]["reason"] == "First"
    trace.step("score", "Second")
    assert len(json.loads(ask(server, "/trace.json")[1])["steps"]) == 2
    for path in ("/trace.jsonl", "/../r/trace.jsonl", "/trace.json?x=1", "/etc/passwd"):
        assert ask(server, path)[0].status == 404
    for method in ("POST", "PUT", "DELETE", "OPTIONS"):
        assert ask(server, method=method)[0].status == 501


@pytest.mark.parametrize("host", ["evil.example", "evil.example:{port}", "127.0.0.1", "127.0.0.1.evil.example:{port}", "[::1]:{port}"])
def test_another_name_for_this_address_is_refused(served, host):
    r, body = ask(served[0], "/trace.json", host=host.format(port=served[0].server_port))
    assert r.status == 403 and "First" not in body
    assert ask(served[0], host=f"localhost:{served[0].server_port}")[0].status == 200


def test_the_page_may_run_only_its_own_script_and_reach_only_its_server(served):
    r, page = ask(served[0])
    header = r.getheader("Content-Security-Policy")
    script = re.search(r"<script>(.*?)</script>", page, re.S)[1]
    assert "'sha256-" + base64.b64encode(hashlib.sha256(script.encode()).digest()).decode() + "'" in header
    assert "unsafe" not in header and "default-src 'none'" in header and "connect-src 'self'" in header
    served[1].end()
    saved = served[1].page.read_text()
    assert "connect-src 'none'" in saved and not re.search(r"(?:src|href)=[\"']?(?:https?:)?//", saved)
    assert "innerHTML" not in saved and "__" not in re.sub(r"<script.*?</script>", "", saved, flags=re.S)


def test_a_missing_run_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        make_server(tmp_path, "nope", 0)
