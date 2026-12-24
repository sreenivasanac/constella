"""The trace page in a browser, in the states a run's file alone does not show. Skipped unless a browser is installed:

uv run --group browser playwright install chromium-headless-shell
uv run --group browser pytest tests/trace/test_page.py
"""

import json
import threading

import pytest

from constella.trace import RunTrace, read_trace
from constella.trace.server import make_server

sync_api = pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except sync_api.Error as e:
            if "playwright install" not in str(e):  # how it reports a missing browser
                raise
            pytest.skip("no browser: uv run --group browser playwright install chromium-headless-shell")
        yield browser
        browser.close()


@pytest.fixture
def open_page(browser, tmp_path):
    """Open the live page of a run without steps, with ``answer`` handling its requests for the log."""
    RunTrace(tmp_path, "r").end()
    server = make_server(tmp_path, "r", port=0)
    threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
    page = browser.new_page()

    def opened(answer):
        page.route("**/trace.json", answer)
        page.goto(f"http://127.0.0.1:{server.server_port}/")
        return page

    yield opened
    page.close()
    server.shutdown()
    server.server_close()


def test_loading_shows_placeholders_and_no_filters(open_page):
    page = open_page(lambda route: None)  # never answered
    sync_api.expect(page.locator("#steps.skeleton li")).to_have_count(6)
    sync_api.expect(page.locator("#filters")).to_be_hidden()
    sync_api.expect(page.locator("#message")).to_be_hidden()


def test_an_unreachable_server_offers_a_retry_and_no_filters(open_page):
    page = open_page(lambda route: route.abort())
    sync_api.expect(page.locator("#message")).to_contain_text("Can't reach the local server.")
    sync_api.expect(page.locator("#message button")).to_have_text("Retry")
    sync_api.expect(page.locator("#filters")).to_be_hidden()
    sync_api.expect(page.locator("#steps li")).to_have_count(0)


def test_a_run_without_steps_says_so_and_filters_come_with_the_first(open_page, tmp_path):
    empty = RunTrace(tmp_path, "empty")
    log = read_trace(empty.log)
    page = open_page(lambda route: route.fulfill(body=json.dumps(log), content_type="application/json"))
    sync_api.expect(page.locator("#message")).to_have_text("No steps recorded yet")
    sync_api.expect(page.locator("#filters")).to_be_hidden()

    with RunTrace(tmp_path, "s") as trace:
        trace.step("score", "First")
    log = read_trace(trace.log)
    sync_api.expect(page.locator("#filters")).to_be_visible(timeout=10_000)  # the page asks again every two seconds
    sync_api.expect(page.locator("#steps li")).to_have_count(1)
    empty.end()
