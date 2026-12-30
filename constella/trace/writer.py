"""The log of one run: ``<root>/<run_id>/trace.jsonl``, and a page beside it that shows it.

``reason`` is free text. Links, email addresses and key-like strings are taken out of it, but a name or a quotation
is not recognised, so whoever writes a reason must keep private details out of it.
"""

from __future__ import annotations

import json
import math
import os
import re
import secrets
import threading
import time
from collections.abc import Iterable, Mapping
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path

from constella.trace.html import render
from constella.trace.redact import MAX_IDS, Redactor, redact_reason

LOG_NAME = "trace.jsonl"
PAGE_NAME = "trace.html"
PAGE_EVERY_S = 2.0
SNIPPET_CHARS = 200
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}")
TOOL = re.compile(r"[a-z][a-z0-9_.-]{0,59}")
SPEND_KEYS = ("requests", "input_tokens", "output_tokens", "asked", "cached", "usd")


def run_folder(root, run_id: str) -> Path:
    if not RUN_ID.fullmatch(run_id):
        raise ValueError("a run id is 1 to 80 letters, digits, dots, dashes and underscores, starting with a letter or digit")
    return Path(root) / run_id


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class Step:
    """A step in progress. Set what is known when it is known; leaving the ``with`` block records it."""

    def __init__(self, seq: int, tool: str, reason: str, params: Mapping | None):
        self.seq, self.tool, self.reason, self.params = seq, tool, reason, params or {}
        self.counts: dict = {}
        self.item_ids: Iterable = ()
        self.spend = None
        self.snippets: Mapping | None = None
        self.started, self.at = time.perf_counter(), _now()


class RunTrace:
    """Append-only log of one run. One writer at a time; its methods may be called from several threads.

    Use it as a context manager so that the end of the run is recorded:

        with RunTrace("runs", "2026-12-23-a") as trace:
            trace.step("overview", "See what is there", counts={"items_in": 900, "groups": 40})
            with trace.running("score", "Check the new categories", params={"provider": "typesafe"}) as step:
                step.spend = score_items(...).spend
    """

    def __init__(self, root, run_id: str):
        self.folder = run_folder(root, run_id)
        self.run_id = run_id
        self.log, self.page = self.folder / LOG_NAME, self.folder / PAGE_NAME
        self._redact = Redactor(secrets.token_bytes(16))
        self._lock = threading.RLock()
        self._snippets: dict[str, str] = {}
        self._page_at = float("-inf")
        self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.folder.chmod(0o700)
        earlier = read_trace(self.log)
        self._seq = max((s["seq"] for s in earlier["steps"]), default=0)
        self._fd = os.open(self.log, os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0), 0o600)
        os.fchmod(self._fd, 0o600)
        if earlier["partial"]:  # a writer that died mid-line: close its line so that ours starts on its own
            os.write(self._fd, b"\n")
        self._append({"kind": "run_start", "run_id": run_id, "at": _now()})

    def __enter__(self) -> RunTrace:
        return self

    def __exit__(self, error_type, error, _) -> None:
        self.end(error=error)

    def step(self, tool: str, reason: str, *, counts: Mapping | None = None, params: Mapping | None = None, item_ids: Iterable = (),
             spend=None, snippets: Mapping | None = None) -> None:
        """Record a finished step. ``counts`` may hold ``items_in`` and ``items_out``, which the page shows in its list.
        ``spend`` is a ``Spend`` or a mapping. ``snippets`` ({item id: text}) go to the page only, never to the log."""
        step = self._begin(tool, reason, params)
        step.counts, step.item_ids, step.spend, step.snippets = counts or {}, item_ids, spend, snippets
        self._write_step(step, "done", timed=False)

    def milestone(self, phase: str, summary: str, *, metrics: Mapping | None = None) -> None:
        """Record a Tier-1 Executive Narrative milestone (phase summary + metrics) in trace.jsonl."""
        if not phase or not phase.strip():
            raise ValueError("milestone phase is required")
        if not summary or not summary.strip():
            raise ValueError("milestone summary is required")
        line = {
            "kind": "milestone",
            "at": _now(),
            "phase": redact_reason(phase.strip()),
            "summary": redact_reason(summary.strip()),
            "metrics": self._redact.mapping(metrics or {}),
        }
        self._append(line)

    def running(self, tool: str, reason: str, *, params: Mapping | None = None):
        """A step that shows as running until its ``with`` block ends, and as failed if the block raises."""
        return _Running(self, self._begin(tool, reason, params))

    def end(self, error: BaseException | None = None) -> None:
        """Record the end of the run and write the final page. Calling it again does nothing."""
        with self._lock:
            if self._fd is None:
                return
            self._append({"kind": "run_end", "at": _now(), "status": "failed" if error else "done"} | ({"error": type(error).__name__} if error else {}), final=True)
            os.close(self._fd)
            self._fd = None

    def _begin(self, tool: str, reason: str, params: Mapping | None) -> Step:
        if not TOOL.fullmatch(tool):
            raise ValueError("a tool is named with lower-case letters, digits, dots, dashes and underscores")
        if not reason or not reason.strip():
            raise ValueError("every step needs a reason")
        with self._lock:
            self._seq += 1
            return Step(self._seq, tool, reason, params)

    def _write_step(self, step: Step, status: str, error: BaseException | None = None, timed: bool = True) -> None:
        ids = list(step.item_ids)
        shown = [self._redact.item_id(i) for i in ids[:MAX_IDS]]
        line = {"kind": "step", "seq": step.seq, "status": status, "at": step.at, "logged": _now(), "tool": step.tool, "reason": redact_reason(step.reason),
                "params": self._redact.mapping(step.params), "counts": self._redact.mapping(step.counts), "item_ids": shown, "items_total": len(ids)}
        spend = asdict(step.spend) if is_dataclass(step.spend) else step.spend or {}
        line["spend"] = {k: spend[k] for k in SPEND_KEYS if isinstance(n := spend.get(k), (int, float)) and not isinstance(n, bool) and math.isfinite(n)}
        if timed and status != "running":
            line["ms"] = round((time.perf_counter() - step.started) * 1000)
        if error is not None:
            line["error"] = type(error).__name__  # its message could quote an item
        for item_id, text in (step.snippets or {}).items():
            self._snippets[self._redact.item_id(item_id)] = " ".join(str(text).split())[:SNIPPET_CHARS]
        self._append(line)

    def _append(self, line: dict, final: bool = False) -> None:
        with self._lock:
            if self._fd is None:
                raise ValueError("this run has ended")
            data = (json.dumps(line, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8", "replace")
            while data:
                data = data[os.write(self._fd, data) :]
            if final or time.monotonic() - self._page_at >= PAGE_EVERY_S:
                self._write_page()

    def _write_page(self) -> None:
        draft = self.folder / f".{PAGE_NAME}.{os.getpid()}.tmp"
        fd = os.open(draft, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            out.write(render(read_trace(self.log) | {"snippets": self._snippets}))
        os.replace(draft, self.page)  # a reader sees the old page or the new one, never half of one
        self._page_at = time.monotonic()


class _Running:
    def __init__(self, trace: RunTrace, step: Step):
        self._trace, self._step = trace, step

    def __enter__(self) -> Step:
        self._trace._write_step(self._step, "running")
        return self._step

    def __exit__(self, error_type, error, _) -> None:
        self._trace._write_step(self._step, "failed" if error else "done", error)


def read_trace(path) -> dict:
    """The log as the page needs it: one entry per step, the later line of a step replacing the earlier one.

    A last line without its newline is still being written, so it is left for the next read. Any other line that
    cannot be read is counted in ``bad_lines``.
    """
    path = Path(path)
    out = {
        "run_id": path.parent.name,
        "started": None,
        "ended": None,
        "run_status": None,
        "error": None,
        "last": None,
        "bad_lines": 0,
        "partial": False,
        "milestones": [],
        "steps": [],
    }
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return out
    *lines, rest = data.split(b"\n")
    out["partial"] = bool(rest)
    steps: dict[int, dict] = {}
    for raw in lines:
        if not raw.strip():
            continue
        try:
            line = json.loads(raw)
            kind, at = line["kind"], line["at"]
            datetime.fromisoformat(at)
            if kind == "step":
                if not isinstance(line["seq"], int) or not isinstance(line["tool"], str):
                    raise TypeError
                steps[line["seq"]] = line
                at = line.get("logged", at)
            elif kind == "milestone":
                if not isinstance(line.get("phase"), str) or not isinstance(line.get("summary"), str):
                    raise TypeError
                out["milestones"].append(line)
            elif kind == "run_start":
                out["started"] = out["started"] or at
            elif kind != "run_end":
                raise ValueError(kind)
        except (ValueError, KeyError, TypeError, RecursionError):
            out["bad_lines"] += 1
            continue
        out["last"] = at
        # anything after an end line means the run went on
        out["ended"], out["run_status"], out["error"] = (at, line.get("status"), line.get("error")) if kind == "run_end" else (None, None, None)
    out["steps"] = [steps[n] for n in sorted(steps)]
    return out


def write_retrospective_bundle(
    trace_path,
    out_path=None,
    *,
    extra_sections: Mapping[str, str] | None = None,
    max_chars: int = 48_000,
) -> str:
    """Emit a compact ``retrospective_bundle.md`` (~8-15k tokens max) from ``trace.jsonl`` for whole-run meta-review.

    Keeps raw 150k+ tool-call logs on disk while surfacing milestones, spend/tool aggregates, failed/slow anomalies,
    and host-supplied sections (Gate 1-4 summaries, owner feedback, tree diffs, benchmark table, blind audit aggregates).
    """
    t = read_trace(trace_path)
    steps = t["steps"]
    total_usd = sum(float(s.get("spend", {}).get("usd", 0.0)) for s in steps)
    total_req = sum(int(s.get("spend", {}).get("requests", 0)) for s in steps)
    total_asked = sum(int(s.get("spend", {}).get("asked", 0)) for s in steps)
    total_cached = sum(int(s.get("spend", {}).get("cached", 0)) for s in steps)

    by_tool: dict[str, dict[str, float]] = {}
    for s in steps:
        bucket = by_tool.setdefault(s["tool"], {"calls": 0, "failed": 0, "usd": 0.0, "ms": 0.0})
        bucket["calls"] += 1
        bucket["failed"] += int(s.get("status") == "failed")
        bucket["usd"] += float(s.get("spend", {}).get("usd", 0.0))
        bucket["ms"] += float(s.get("ms", 0.0))

    lines = [
        f"# Run Retrospective Bundle — `{t['run_id']}`",
        "",
        "## 1. Run Overview",
        f"- **Status:** {t['run_status'] or 'in_progress'}" + (f" (`{t['error']}`)" if t.get("error") else ""),
        f"- **Started:** {t['started'] or '-'}  |  **Ended:** {t['ended'] or '-'}",
        f"- **Total steps:** {len(steps)}  |  **Milestones:** {len(t['milestones'])}  |  **Bad log lines:** {t['bad_lines']}",
        f"- **Total spend:** `${total_usd:.4f}` ({total_req} requests, {total_asked} asked, {total_cached} cached)",
        "",
    ]

    if t["milestones"]:
        lines.append("## 2. Executive Narrative Milestones")
        for m in t["milestones"]:
            metrics_str = ""
            if m.get("metrics"):
                metrics_str = " — " + ", ".join(f"{k}={v}" for k, v in m["metrics"].items())
            lines.append(f"- **[{m['at']}] {m['phase']}:** {m['summary']}{metrics_str}")
        lines.append("")

    if by_tool:
        lines.append("## 3. Tool & Spend Breakdown")
        lines.append("| Tool | Calls | Failed | Spend (USD) | Total Time (s) |")
        lines.append("|---|---:|---:|---:|---:|")
        for tool, stats_row in sorted(by_tool.items(), key=lambda x: (-x[1]["usd"], -x[1]["calls"], x[0])):
            lines.append(
                f"| `{tool}` | {int(stats_row['calls'])} | {int(stats_row['failed'])} | ${stats_row['usd']:.4f} | {stats_row['ms'] / 1000:.1f} |"
            )
        lines.append("")

    failed_steps = [s for s in steps if s.get("status") == "failed"]
    slow_steps = sorted((s for s in steps if (s.get("ms") or 0) >= 10_000), key=lambda s: -(s.get("ms") or 0))[:10]
    if failed_steps or slow_steps:
        lines.append("## 4. Anomalies (Failures & Slow Steps >=10s)")
        for s in failed_steps[:15]:
            lines.append(f"- **FAILED step #{s['seq']} `{s['tool']}`** ({s.get('error', 'Error')}): {s.get('reason', '')}")
        for s in slow_steps:
            lines.append(f"- **SLOW step #{s['seq']} `{s['tool']}`** ({s['ms'] / 1000:.1f}s): {s.get('reason', '')}")
        lines.append("")

    for title, body in (extra_sections or {}).items():
        if body and body.strip():
            lines.append(f"## {title}")
            lines.append(body.strip())
            lines.append("")

    text = "\n".join(lines).strip() + "\n"
    if len(text) > max_chars:
        text = text[: max_chars - 60].rstrip() + "\n\n*(truncated to compact bundle budget; inspect trace.jsonl for full log)*\n"

    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")
    return text


def list_runs(root) -> list[dict]:
    """The runs under ``root``, latest first: run_id, started, last, steps, usd and whether it ended."""
    found = []
    for log in Path(root).glob(f"*/{LOG_NAME}"):
        t = read_trace(log)
        found.append({"run_id": t["run_id"], "started": t["started"], "last": t["last"], "steps": len(t["steps"]),
                      "usd": sum(s.get("spend", {}).get("usd", 0) for s in t["steps"]), "status": t["run_status"] or "no end recorded"})
    return sorted(found, key=lambda r: r["last"] or "", reverse=True)
