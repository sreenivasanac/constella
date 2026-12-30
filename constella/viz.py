"""Full-corpus cluster map visualization & Lean Phase 2B.1 spatial primitives.

Provides:
- ``compute_map_coords``: deterministic UMAP 2-D projection (zero downsampling up to ``DEFAULT_MAX_POINTS = 15_000``).
- ``draw_map``: coordinate-gridded static PNG with top ~35 cluster labels capped for legibility at k=120-200.
- ``draw_interactive_map``: self-contained durable HTML explorer with pan, zoom, hover across all clusters,
  search highlight, and a mouse lasso tool exporting exact ``map_region`` polygon syntax.
- ``map_region``: exact 2-D spatial selection (``box``, ``circle``, ``polygon``) over persisted coordinates.
- ``map_overlay``: $0 PNG overlay highlighting arbitrary item sets over muted background points (zero UMAP recompute).

Needs the ``viz`` extra for UMAP/matplotlib PNG rendering; ``map_region`` and ``draw_interactive_map`` work with numpy alone.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from constella.core.groups import Group

INSTALL_HINT = "the map needs the viz extra: uv sync --extra viz, or uv add 'constella[viz]'"
DEFAULT_MAX_POINTS = 15_000  # zero downsampling up to 15k items (LD-35)
NAMED_GROUPS = 35  # cap static PNG labels to top ~30-40 clusters by size so k=120-200 stays legible
OVERLAY_PALETTE = ("#e11d48", "#f59e0b", "#0ea5e9", "#10b981", "#8b5cf6")


@dataclass(frozen=True)
class MapData:
    """2-D UMAP projection coordinates and cluster metadata reusable across PNG, HTML, overlays, and map_region."""

    ids: tuple[str, ...]
    xy: np.ndarray  # shape (N, 2), float32
    group_ids: tuple[int, ...]
    group_sizes: dict[int, int] = field(default_factory=dict)
    group_names: dict[int, str] = field(default_factory=dict)


def _sample_rows(ids: Sequence[str], groups: Sequence[Group], max_points: int) -> tuple[list[int], dict[int, list[int]]]:
    """Deterministically pick up to ``max_points`` items, stratified across groups.

    Returns ``(chosen_global_rows, {group_id: [positions inside chosen_global_rows]})``.
    """
    row = {item_id: n for n, item_id in enumerate(ids)}
    rng = np.random.default_rng(0)
    active = [g for g in groups if g.ids]
    if len(active) > max_points:
        active = sorted(active, key=lambda g: (-len(g.ids), g.id))[:max_points]
        alloc = [1] * len(active)
    else:
        raw = [max_points * len(g.ids) / len(ids) for g in active]
        alloc = [min(len(g.ids), max(1, int(r))) for g, r in zip(active, raw)]
        while sum(alloc) > max_points:
            idx = max((i for i, n in enumerate(alloc) if n > 1), key=lambda i: (alloc[i] - raw[i], alloc[i]))
            alloc[idx] -= 1
        while sum(alloc) < max_points:
            candidates = [i for i, g in enumerate(active) if alloc[i] < len(g.ids)]
            if not candidates:
                break
            idx = max(candidates, key=lambda i: raw[i] - alloc[i])
            alloc[idx] += 1
    chosen: list[int] = []
    group_pos: dict[int, list[int]] = {}
    for g, n in zip(active, alloc):
        g_rows = np.array([row[i] for i in g.ids])
        picked = g_rows if n == len(g_rows) else rng.choice(g_rows, size=n, replace=False)
        start = len(chosen)
        chosen.extend(int(r) for r in picked)
        group_pos[g.id] = list(range(start, len(chosen)))
    return chosen, group_pos


def compute_map_coords(
    vectors: np.ndarray,
    ids: Sequence[str],
    groups: Sequence[Group],
    *,
    names: Mapping[int, str] | None = None,
    max_points: int | None = DEFAULT_MAX_POINTS,
) -> MapData:
    """Compute 2-D UMAP coordinates once for up to ``max_points`` items (default 15,000, zero downsampling below that)."""
    try:
        import umap
    except ImportError as ex:
        raise ImportError(INSTALL_HINT) from ex
    if len(ids) < 5:
        raise ValueError("a map needs at least 5 items")
    if max_points is not None and len(ids) > max_points:
        chosen, group_pos = _sample_rows(ids, groups, max_points)
        plotted_vectors = vectors[chosen]
        plotted_ids = tuple(ids[r] for r in chosen)
    else:
        row = {item_id: n for n, item_id in enumerate(ids)}
        group_pos = {g.id: [row[i] for i in g.ids] for g in groups if g.ids}
        plotted_vectors = vectors
        plotted_ids = tuple(ids)
    n_plotted = len(plotted_vectors)
    if n_plotted < 5:
        raise ValueError("a map needs at least 5 items")
    neighbours = min(15, n_plotted - 1)
    xy = umap.UMAP(
        random_state=0,
        n_jobs=1,
        n_neighbors=neighbours,
        init="spectral" if n_plotted > 10 else "random",
    ).fit_transform(plotted_vectors).astype(np.float32)

    gid_arr = [-1] * n_plotted
    for gid, positions in group_pos.items():
        for pos in positions:
            gid_arr[pos] = gid
    group_sizes = {g.id: g.size for g in groups}
    group_names = {g.id: (names or {}).get(g.id, f"g{g.id} ({g.size})") for g in groups}
    return MapData(
        ids=plotted_ids,
        xy=xy,
        group_ids=tuple(gid_arr),
        group_sizes=group_sizes,
        group_names=group_names,
    )


def draw_map(
    vectors: np.ndarray | None,
    ids: Sequence[str],
    groups: Sequence[Group],
    path,
    names: dict[int, str] | None = None,
    max_points: int | None = DEFAULT_MAX_POINTS,
    *,
    coords: MapData | None = None,
    max_labels: int = NAMED_GROUPS,
) -> Path:
    """Write a coordinate-gridded static PNG with one dot per item, coloured by group, and return its absolute path.

    Static PNG labels are capped at the top ``max_labels`` clusters by size (~35) so ``k=120-200`` stays legible.
    Pass ``coords`` from ``compute_map_coords`` to reuse cached UMAP coordinates without recomputing.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as ex:
        raise ImportError(INSTALL_HINT) from ex

    data = coords if coords is not None else compute_map_coords(vectors, ids, groups, names=names, max_points=max_points)
    by_gid: dict[int, list[int]] = {}
    for idx, gid in enumerate(data.group_ids):
        if gid >= 0:
            by_gid.setdefault(gid, []).append(idx)

    # Top clusters by full size get static labels on PNG
    ranked_gids = sorted(by_gid, key=lambda gid: (-data.group_sizes.get(gid, len(by_gid[gid])), gid))
    labeled = set(ranked_gids[: max(0, max_labels)])

    figure, axes = plt.subplots(figsize=(11, 8.5))
    cmap = plt.get_cmap("gist_ncar")
    for gid in ranked_gids:
        pts = data.xy[by_gid[gid]]
        axes.scatter(pts[:, 0], pts[:, 1], s=5, alpha=0.78, linewidths=0, color=cmap((gid * 0.618) % 0.95))
        if gid in labeled:
            label = (names or {}).get(gid) or data.group_names.get(gid) or f"g{gid} ({data.group_sizes.get(gid, len(pts))})"
            med = np.median(pts, axis=0)
            axes.annotate(
                label,
                med,
                fontsize=7,
                bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.72},
            )
    axes.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)
    axes.set_xlabel("UMAP X")
    axes.set_ylabel("UMAP Y")
    axes.tick_params(labelsize=8)
    path = Path(path).absolute()
    figure.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(figure)
    return path


def _point_in_polygon(x: float, y: float, polygon: Sequence[tuple[float, float]]) -> bool:
    """Standard ray-casting point-in-polygon check."""
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def map_region(
    coords: MapData | Mapping[str, tuple[float, float]],
    shape: str,
    params: Sequence[float] | Sequence[tuple[float, float]],
) -> list[str]:
    """Select item IDs inside a 2-D ``box``, ``circle``, or ``polygon`` region.

    - ``box``: ``(x1, y1, x2, y2)`` (inclusive; corners normalized automatically)
    - ``circle``: ``(cx, cy, radius)`` (inclusive Euclidean radius >= 0)
    - ``polygon``: sequence of ``(x, y)`` vertices (at least 3 vertices)
    """
    if isinstance(coords, MapData):
        items = [(item_id, float(pt[0]), float(pt[1])) for item_id, pt in zip(coords.ids, coords.xy)]
    else:
        items = [(item_id, float(pt[0]), float(pt[1])) for item_id, pt in coords.items()]

    kind = shape.strip().lower()
    if kind == "box":
        if len(params) != 4:
            raise ValueError("box requires 4 numbers: (x1, y1, x2, y2)")
        x1, y1, x2, y2 = (float(v) for v in params)
        lo_x, hi_x = min(x1, x2), max(x1, x2)
        lo_y, hi_y = min(y1, y2), max(y1, y2)
        return [item_id for item_id, x, y in items if lo_x <= x <= hi_x and lo_y <= y <= hi_y]
    if kind == "circle":
        if len(params) != 3:
            raise ValueError("circle requires 3 numbers: (cx, cy, radius)")
        cx, cy, r = (float(v) for v in params)
        if r < 0 or not math.isfinite(r):
            raise ValueError("circle radius must be finite and >= 0")
        r2 = r * r
        return [item_id for item_id, x, y in items if (x - cx) ** 2 + (y - cy) ** 2 <= r2]
    if kind == "polygon":
        verts = [(float(p[0]), float(p[1])) for p in params]
        if len(verts) < 3:
            raise ValueError("polygon requires at least 3 (x, y) vertices")
        min_x = min(v[0] for v in verts)
        max_x = max(v[0] for v in verts)
        min_y = min(v[1] for v in verts)
        max_y = max(v[1] for v in verts)
        return [
            item_id
            for item_id, x, y in items
            if min_x <= x <= max_x and min_y <= y <= max_y and _point_in_polygon(x, y, verts)
        ]
    raise ValueError(f"unsupported region shape {shape!r}; expected 'box', 'circle', or 'polygon'")


def map_overlay(
    coords: MapData,
    highlight_sets: Mapping[str, Set[str]],
    path,
    *,
    title: str | None = None,
) -> Path:
    """Render a $0 PNG overlaying named item sets brightly over muted background points (zero UMAP recompute)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as ex:
        raise ImportError(INSTALL_HINT) from ex

    figure, axes = plt.subplots(figsize=(11, 8.5))
    axes.scatter(coords.xy[:, 0], coords.xy[:, 1], s=4, alpha=0.22, linewidths=0, color="#94a3b8", label="background")
    for idx, (name, member_ids) in enumerate(highlight_sets.items()):
        mask = [i for i, item_id in enumerate(coords.ids) if item_id in member_ids]
        if not mask:
            continue
        pts = coords.xy[mask]
        color = OVERLAY_PALETTE[idx % len(OVERLAY_PALETTE)]
        axes.scatter(pts[:, 0], pts[:, 1], s=14, alpha=0.92, linewidths=0.3, edgecolors="white", color=color, label=f"{name} ({len(mask)})")

    axes.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)
    axes.set_xlabel("UMAP X")
    axes.set_ylabel("UMAP Y")
    if title:
        axes.set_title(title, fontsize=11)
    axes.legend(loc="upper right", fontsize=8, framealpha=0.88)
    path = Path(path).absolute()
    figure.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(figure)
    return path


_INTERACTIVE_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Constella Interactive Cluster Map</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; display: flex; flex-direction: column; height: 100vh; }
  header { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; padding: 10px 14px; background: #1e293b; border-bottom: 1px solid #334155; font-size: 13px; }
  header input, header button { padding: 6px 10px; border-radius: 6px; border: 1px solid #475569; background: #0f172a; color: #f8fafc; font-size: 13px; }
  header button { cursor: pointer; background: #334155; }
  header button.active { background: #2563eb; border-color: #3b82f6; }
  #stage { position: relative; flex: 1; overflow: hidden; }
  canvas { display: block; width: 100%; height: 100%; cursor: grab; }
  canvas.lasso { cursor: crosshair; }
  #tip { position: absolute; pointer-events: none; background: rgba(15,23,42,0.95); border: 1px solid #475569; border-radius: 6px; padding: 6px 9px; font-size: 12px; max-width: 340px; display: none; }
  #lasso-out { padding: 8px 14px; background: #1e293b; border-top: 1px solid #334155; font-family: ui-monospace, monospace; font-size: 12px; white-space: nowrap; overflow-x: auto; display: none; }
</style>
</head>
<body>
<header>
  <strong>Cluster Map</strong>
  <span id="meta"></span>
  <input id="search" type="search" placeholder="Search cluster label or snippet..." style="min-width:220px">
  <button id="btn-lasso" type="button">Mouse Lasso: Off</button>
  <button id="btn-reset" type="button">Reset View</button>
</header>
<div id="stage">
  <canvas id="cv"></canvas>
  <div id="tip"></div>
</div>
<div id="lasso-out"></div>
<script type="application/json" id="map-data">__MAP_DATA__</script>
<script>
"use strict";
const DATA = JSON.parse(document.getElementById("map-data").textContent);
const cv = document.getElementById("cv"), ctx = cv.getContext("2d");
const tip = document.getElementById("tip"), out = document.getElementById("lasso-out");
const searchEl = document.getElementById("search"), btnLasso = document.getElementById("btn-lasso");
document.getElementById("meta").textContent = DATA.points.length.toLocaleString() + " items · " + Object.keys(DATA.groups).length + " groups";

let xs = DATA.points.map(p => p[1]), ys = DATA.points.map(p => p[2]);
const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
const padX = (maxX - minX || 1) * 0.08, padY = (maxY - minY || 1) * 0.08;
let view = { cx: (minX + maxX) / 2, cy: (minY + maxY) / 2, scale: 1 };
let lassoMode = false, dragging = false, dragStart = null, poly = [], selectedIds = new Set(), query = "";

function colorFor(gid) {
  const h = Math.round(((gid * 137.508) % 360 + 360) % 360);
  return "hsl(" + h + ", 72%, 58%)";
}
function worldToScreen(x, y) {
  const w = cv.width, h = cv.height;
  const spanX = (maxX - minX + 2 * padX) / view.scale;
  const spanY = (maxY - minY + 2 * padY) / view.scale;
  const span = Math.max(spanX / w, spanY / h);
  return [w / 2 + (x - view.cx) / span, h / 2 - (y - view.cy) / span];
}
function screenToWorld(sx, sy) {
  const w = cv.width, h = cv.height;
  const spanX = (maxX - minX + 2 * padX) / view.scale;
  const spanY = (maxY - minY + 2 * padY) / view.scale;
  const span = Math.max(spanX / w, spanY / h);
  return [view.cx + (sx - w / 2) * span, view.cy - (sy - h / 2) * span];
}
function inPoly(x, y, pts) {
  let inside = false;
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    const [xi, yi] = pts[i], [xj, yj] = pts[j];
    if (((yi > y) !== (yj > y)) && (x < (xj - xi) * (y - yi) / ((yj - yi) || 1e-12) + xi)) inside = !inside;
  }
  return inside;
}
function resize() { cv.width = cv.clientWidth * devicePixelRatio; cv.height = cv.clientHeight * devicePixelRatio; draw(); }
function draw() {
  const w = cv.width, h = cv.height;
  ctx.clearRect(0, 0, w, h);
  const r = Math.max(2, 2.5 * devicePixelRatio);
  const q = query.toLowerCase();
  for (const p of DATA.points) {
    const [id, x, y, gid] = p;
    const [sx, sy] = worldToScreen(x, y);
    if (sx < -10 || sx > w + 10 || sy < -10 || sy > h + 10) continue;
    const gname = DATA.groups[gid] || ("g" + gid);
    const snip = DATA.snippets[id] || "";
    const match = !q || gname.toLowerCase().includes(q) || snip.toLowerCase().includes(q);
    const sel = selectedIds.has(id);
    ctx.globalAlpha = sel ? 1.0 : (match ? 0.8 : 0.1);
    ctx.fillStyle = sel ? "#f43f5e" : colorFor(gid);
    ctx.beginPath(); ctx.arc(sx, sy, sel ? r * 1.4 : r, 0, Math.PI * 2); ctx.fill();
  }
  ctx.globalAlpha = 1;
  if (poly.length > 1) {
    ctx.strokeStyle = "#38bdf8"; ctx.lineWidth = 2 * devicePixelRatio;
    ctx.beginPath();
    poly.forEach(([wx, wy], i) => { const [sx, sy] = worldToScreen(wx, wy); if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy); });
    ctx.closePath(); ctx.stroke();
  }
}
cv.addEventListener("wheel", (e) => { e.preventDefault(); view.scale = Math.min(40, Math.max(0.4, view.scale * (e.deltaY < 0 ? 1.18 : 0.85))); draw(); }, { passive: false });
cv.addEventListener("mousedown", (e) => {
  const rect = cv.getBoundingClientRect();
  const sx = (e.clientX - rect.left) * devicePixelRatio, sy = (e.clientY - rect.top) * devicePixelRatio;
  dragging = true;
  if (lassoMode) { poly = [screenToWorld(sx, sy)]; selectedIds.clear(); }
  else { dragStart = { sx, sy, cx: view.cx, cy: view.cy }; }
});
cv.addEventListener("mousemove", (e) => {
  const rect = cv.getBoundingClientRect();
  const sx = (e.clientX - rect.left) * devicePixelRatio, sy = (e.clientY - rect.top) * devicePixelRatio;
  if (dragging && lassoMode) { poly.push(screenToWorld(sx, sy)); draw(); return; }
  if (dragging && dragStart) {
    const [wx0, wy0] = screenToWorld(dragStart.sx, dragStart.sy), [wx1, wy1] = screenToWorld(sx, sy);
    view.cx = dragStart.cx - (wx1 - wx0); view.cy = dragStart.cy - (wy1 - wy0); draw(); return;
  }
  let best = null, bestD = 12 * devicePixelRatio;
  for (const p of DATA.points) {
    const [px, py] = worldToScreen(p[1], p[2]);
    const d = Math.hypot(px - sx, py - sy);
    if (d < bestD) { bestD = d; best = p; }
  }
  if (best) {
    const [id, x, y, gid] = best;
    const gname = DATA.groups[gid] || ("g" + gid);
    const snip = DATA.snippets[id] || "";
    tip.textContent = gname + " · " + id + " (" + x.toFixed(2) + ", " + y.toFixed(2) + ")" + (snip ? "\\n" + snip : "");
    tip.style.left = (e.clientX - rect.left + 12) + "px"; tip.style.top = (e.clientY - rect.top + 12) + "px"; tip.style.display = "block";
  } else { tip.style.display = "none"; }
});
addEventListener("mouseup", () => {
  if (dragging && lassoMode && poly.length >= 3) {
    const step = Math.max(1, Math.floor(poly.length / 24));
    const simplified = poly.filter((_, i) => i % step === 0).map(([x, y]) => [Number(x.toFixed(4)), Number(y.toFixed(4))]);
    poly = simplified;
    selectedIds = new Set(DATA.points.filter(p => inPoly(p[1], p[2], simplified)).map(p => p[0]));
    const sampled = simplified.map(([x, y]) => x + "," + y).join(";");
    const cmd = "map_region " + (DATA.map_id || "<map_id>") + " polygon " + sampled + " | as @lasso | count";
    out.textContent = "Selected " + selectedIds.size + " items · " + cmd;
    out.style.display = "block";
    draw();
  }
  dragging = false; dragStart = null;
});
btnLasso.addEventListener("click", () => { lassoMode = !lassoMode; btnLasso.classList.toggle("active", lassoMode); btnLasso.textContent = "Mouse Lasso: " + (lassoMode ? "On" : "Off"); cv.classList.toggle("lasso", lassoMode); });
document.getElementById("btn-reset").addEventListener("click", () => { view = { cx: (minX + maxX) / 2, cy: (minY + maxY) / 2, scale: 1 }; poly = []; selectedIds.clear(); out.style.display = "none"; draw(); });
searchEl.addEventListener("input", () => { query = searchEl.value.trim(); draw(); });
addEventListener("resize", resize);
resize();
</script>
</body>
</html>
"""


def draw_interactive_map(
    coords: MapData,
    path,
    *,
    snippets: Mapping[str, str] | None = None,
    map_id: str = "",
) -> Path:
    """Write a durable, self-contained interactive HTML explorer (pan/zoom/hover across all clusters + mouse lasso)."""
    payload = {
        "map_id": map_id,
        "groups": {str(gid): name for gid, name in coords.group_names.items()},
        "points": [
            [item_id, round(float(pt[0]), 4), round(float(pt[1]), 4), int(gid)]
            for item_id, pt, gid in zip(coords.ids, coords.xy, coords.group_ids)
        ],
        "snippets": {k: str(v)[:180] for k, v in (snippets or {}).items()},
    }
    encoded = (
        json.dumps(payload, ensure_ascii=False)
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )
    out = Path(path).absolute()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_INTERACTIVE_HTML_TEMPLATE.replace("__MAP_DATA__", encoded), encoding="utf-8")
    return out
