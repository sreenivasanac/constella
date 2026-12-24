"""A picture of the groups, for a person or an agent that can open images. Needs the ``viz`` extra."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from constella.core.groups import Group

INSTALL_HINT = "the map needs the viz extra: uv sync --extra viz, or uv add 'constella[viz]'"
NAMED_GROUPS = 40  # more names than this cover the points


def draw_map(vectors: np.ndarray, ids: Sequence[str], groups: Sequence[Group], path, names: dict[int, str] | None = None) -> Path:
    """Write a PNG with one dot per item, coloured by group, and return its absolute path.

    ``names`` replaces "g3 (41)" for the groups it holds. Distances between far-apart groups mean little in such a map.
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
    row = {item_id: n for n, item_id in enumerate(ids)}
    neighbours = min(15, len(ids) - 1)
    xy = umap.UMAP(random_state=0, n_jobs=1, n_neighbors=neighbours, init="spectral" if len(ids) > 10 else "random").fit_transform(vectors)
    figure, axes = plt.subplots(figsize=(10, 8))
    for g in groups:
        points = xy[[row[i] for i in g.ids]]
        axes.scatter(points[:, 0], points[:, 1], s=6, color=plt.get_cmap("gist_ncar")((g.id * 0.618) % 0.95))
        if g.id < NAMED_GROUPS:
            axes.annotate((names or {}).get(g.id, f"g{g.id} ({g.size})"), np.median(points, axis=0), fontsize=7)
    axes.axis("off")
    path = Path(path).absolute()
    figure.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(figure)
    return path
