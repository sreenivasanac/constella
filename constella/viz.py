"""A picture of the groups, for a person or an agent that can open images. Needs the ``viz`` extra."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from constella.core.groups import Group

INSTALL_HINT = "the map needs the viz extra: uv sync --extra viz, or uv add 'constella[viz]'"
NAMED_GROUPS = 40  # more names than this cover the points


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


def draw_map(vectors: np.ndarray, ids: Sequence[str], groups: Sequence[Group], path, names: dict[int, str] | None = None,
             max_points: int | None = 2000) -> Path:
    """Write a PNG with one dot per item, coloured by group, and return its absolute path.

    ``names`` replaces "g3 (41)" for the groups it holds. Distances between far-apart groups mean little in such a map.
    When ``max_points`` is set and there are more items, a deterministic stratified sample is plotted while default labels keep full sizes.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import umap
    except ImportError as ex:
        raise ImportError(INSTALL_HINT) from ex
    if len(ids) < 5:
        raise ValueError("a map needs at least 5 items")
    if max_points is not None and len(ids) > max_points:
        chosen, group_pos = _sample_rows(ids, groups, max_points)
        vectors = vectors[chosen]
    else:
        row = {item_id: n for n, item_id in enumerate(ids)}
        group_pos = {g.id: [row[i] for i in g.ids] for g in groups if g.ids}
    n_plotted = len(vectors)
    if n_plotted < 5:
        raise ValueError("a map needs at least 5 items")
    neighbours = min(15, n_plotted - 1)
    xy = umap.UMAP(random_state=0, n_jobs=1, n_neighbors=neighbours, init="spectral" if n_plotted > 10 else "random").fit_transform(vectors)
    figure, axes = plt.subplots(figsize=(10, 8))
    for g in groups:
        if g.id not in group_pos:
            continue
        points = xy[group_pos[g.id]]
        axes.scatter(points[:, 0], points[:, 1], s=6, color=plt.get_cmap("gist_ncar")((g.id * 0.618) % 0.95))
        if g.id < NAMED_GROUPS:
            axes.annotate((names or {}).get(g.id, f"g{g.id} ({g.size})"), np.median(points, axis=0), fontsize=7)
    axes.axis("off")
    path = Path(path).absolute()
    figure.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(figure)
    return path
