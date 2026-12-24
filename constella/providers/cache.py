"""Paid answers, kept by the exact question and text they belong to."""

from __future__ import annotations

import asyncio
import inspect
import json
import sqlite3
import threading
from collections.abc import Awaitable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol

KEYS_PER_QUERY = 500  # SQLite builds allow at least 999 parameters in a statement
BUSY_TIMEOUT_MS = 30_000  # two runs may share one file; each write is short


@dataclass(frozen=True)
class Answer:
    """One decision. ``confidence`` is each provider's own formula, so it cannot be compared between providers;
    use ``value`` and the probabilities for cut-offs."""

    value: float | None = None  # yes/no: P(yes); score: 0..1; choice: probability of the winner, when the provider gives it
    selected: str | None = None  # choice: the winning option's id
    confidence: float | None = None
    option_probabilities: dict[str, float] | None = None  # choice: by option id
    level_probabilities: tuple[float, ...] | None = None  # score: lowest level first


Entry = tuple[str, str, str, Answer]  # (provider, model, layout, answer)


class ScoreCache(Protocol):
    """Any object with these two methods is a cache. Both may be plain or async; plain ones run in a worker thread."""

    def get_many(self, keys: Sequence[str]) -> dict[str, Answer] | Awaitable[dict[str, Answer]]: ...

    def put_many(self, entries: Mapping[str, Entry]) -> None | Awaitable[None]: ...


def is_async(cache) -> bool:
    return inspect.iscoroutinefunction(cache.get_many) or inspect.iscoroutinefunction(cache.put_many)


async def call(method, *args):
    """Call a cache method, whichever kind it is, without blocking the event loop."""
    if inspect.iscoroutinefunction(method):
        return await method(*args)
    result = await asyncio.to_thread(method, *args)
    return await result if inspect.isawaitable(result) else result


class DiskCache:
    """A cache in one SQLite file, safe to use from several threads and from more than one process."""

    def __init__(self, path):
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False, timeout=BUSY_TIMEOUT_MS / 1000)
        self._db.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
        self._db.execute("PRAGMA journal_mode = WAL")
        with self._db:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS score_cache (cache_key TEXT PRIMARY KEY, provider TEXT NOT NULL, model TEXT NOT NULL,"
                " layout TEXT NOT NULL, value REAL, selected TEXT, confidence REAL, probabilities_json TEXT, created_at TEXT NOT NULL)"
            )

    def get_many(self, keys: Sequence[str]) -> dict[str, Answer]:
        found = {}
        keys = list(dict.fromkeys(keys))
        for start in range(0, len(keys), KEYS_PER_QUERY):
            batch = keys[start : start + KEYS_PER_QUERY]
            with self._lock:
                rows = self._db.execute(
                    "SELECT cache_key, value, selected, confidence, probabilities_json FROM score_cache"
                    f" WHERE cache_key IN ({','.join('?' * len(batch))})", batch).fetchall()
            for key, value, selected, confidence, probabilities in rows:
                p = json.loads(probabilities) if probabilities else None
                found[key] = Answer(value, selected, confidence, p if isinstance(p, dict) else None, tuple(p) if isinstance(p, list) else None)
        return found

    def put_many(self, entries: Mapping[str, Entry]) -> None:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        rows = []
        for key, (provider, model, layout, a) in entries.items():
            p = a.option_probabilities if a.option_probabilities is not None else a.level_probabilities
            rows.append((key, provider, model, layout, a.value, a.selected, a.confidence, None if p is None else json.dumps(p), now))
        with self._lock, self._db:
            self._db.executemany("INSERT OR REPLACE INTO score_cache VALUES (?,?,?,?,?,?,?,?,?)", rows)

    def close(self) -> None:
        with self._lock:
            self._db.close()
