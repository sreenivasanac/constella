"""Calling our own async functions from ordinary code."""

import asyncio
import threading


def run(coroutine):
    """Run a coroutine from ordinary code. ``asyncio.run`` refuses inside a running event loop, so there it runs on a
    thread of its own, and the caller (with its loop) waits."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine)
    result: dict = {}

    def work():
        try:
            result["value"] = asyncio.run(coroutine)
        except BaseException as ex:  # noqa: BLE001  (handed to the caller below)
            result["error"] = ex

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    thread.join()
    if "error" in result:
        raise result["error"]
    return result["value"]
