"""Embedding groups: a way to SELECT items, never a label to apply wholesale.

A host groups a set, shows the groups, picks one, and may group that subset
again. Every label is still checked per item afterwards.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

MAX_GROUPS = 40  # a target, not a limit: 40 groups x 3 samples of 100 characters fits an overview of about 4,000 tokens
ITEMS_PER_GROUP = 8  # fewer items than this per group and the groups stop being worth reading
N_CENTRAL = 3
N_SPREAD = 2
DEFAULT_SEED = 0
DEFAULT_NEIGHBORS = 15
KNN_BLOCK_ROWS = 1000  # rows compared with all others at once; with 30,000 items a block takes about 120 MB
MIN_EDGE_WEIGHT = 1e-6  # Leiden needs positive weights, and a cosine can be zero or negative
# The range and length of the search for a group count; a higher resolution gives more groups
LEIDEN_RES_LOW = 0.05
LEIDEN_RES_HIGH = 120.0  # reaches k=200 reliably on ~8k corpora; the search still raises it if needed
LEIDEN_SEARCH_STEPS = 18


@dataclass
class Group:
    id: int  # 0 is the largest group; stable for the same input and seed
    ids: list  # member ids, in input order
    size: int
    centroid: np.ndarray  # unit-length float32
    cohesion: float  # mean cosine similarity of the members to the centroid; 1.0 is as tight as it gets
    central: list  # ids of the members nearest the centre, nearest first
    spread: list  # ids of a few members far from the centre and from each other


def normalise(vectors: np.ndarray) -> np.ndarray:
    """Return the rows as unit-length float32. Rejects anything that is not a 2-D numpy array."""
    if not isinstance(vectors, np.ndarray) or vectors.ndim != 2:
        raise TypeError("vectors must be a 2-D numpy array (float32), not a Python list")
    v = vectors.astype(np.float32, copy=False)
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.where(norms == 0, 1, norms)


def choose_k(n: int, max_groups: int = MAX_GROUPS) -> int:
    """k comes from what the reader can take in (the token budget), not from the data."""
    return max(1, min(max_groups, math.ceil(n / ITEMS_PER_GROUP)))


def _spread(members: np.ndarray, centroid: np.ndarray, skip: set, n: int) -> list[int]:
    """Farthest-point picks: start far from the centre, then keep taking the member
    farthest from everything picked so far. Shows the edges of a group."""
    free = [i for i in range(len(members)) if i not in skip]
    if not free or n <= 0:
        return []
    sims = members[free] @ centroid
    picked = [free[int(np.argmin(sims))]]
    nearest = members[free] @ members[picked[0]]  # highest similarity to anything picked
    while len(picked) < min(n, len(free)):
        nxt = int(np.argmin(nearest))
        if free[nxt] in picked:
            break
        picked.append(free[nxt])
        nearest = np.maximum(nearest, members[free] @ members[free[nxt]])
    return picked


def _knn_graph(v: np.ndarray, n_neighbors: int) -> tuple[Any, list[float]]:
    """An undirected igraph graph that joins each row to its nearest rows, and the cosine of each edge.

    Edges are sorted, so the same rows always give Leiden the same graph.
    """
    import igraph

    n = len(v)
    near_count = min(n_neighbors, n - 1)
    pairs, cosines = [], []
    for start in range(0, n, KNN_BLOCK_ROWS):
        sims = v[start : start + KNN_BLOCK_ROWS] @ v.T
        rows = np.arange(start, start + len(sims), dtype=np.int64)  # a pair's number passes 32 bits from 46,341 rows
        sims[rows - start, rows] = -np.inf  # an item is not its own neighbour
        near = np.argpartition(-sims, near_count - 1, axis=1)[:, :near_count]
        cosines.append(np.take_along_axis(sims, near, axis=1).ravel())
        rows, near = np.repeat(rows, near_count), near.ravel()
        pairs.append(np.minimum(rows, near) * n + np.maximum(rows, near))  # one number per pair, lower row first

    # two items that are each other's neighbour were found twice: one edge, with the higher of the two cosines
    edges, edge_of = np.unique(np.concatenate(pairs), return_inverse=True)
    weights = np.full(len(edges), MIN_EDGE_WEIGHT)
    np.maximum.at(weights, edge_of, np.concatenate(cosines))
    graph = igraph.Graph(n=n, edges=np.column_stack(np.divmod(edges, n)).tolist(), directed=False)
    return graph, weights.tolist()


def _leiden(graph, weights: list[float], resolution: float, seed: int) -> np.ndarray:
    """One Leiden pass: a group number for each row."""
    import leidenalg

    found = leidenalg.find_partition(
        graph, leidenalg.RBConfigurationVertexPartition, weights=weights, resolution_parameter=resolution, seed=seed
    )
    return np.array(found.membership)


def _leiden_near(graph, weights: list[float], target: int, seed: int) -> np.ndarray:
    """The Leiden pass whose group count is nearest the target, by bisecting the resolution on a log scale."""
    low, high, high_is_a_guess = LEIDEN_RES_LOW, LEIDEN_RES_HIGH, True
    best, best_miss = np.empty(0, dtype=int), (math.inf, 0)
    for _ in range(LEIDEN_SEARCH_STEPS):
        resolution = math.sqrt(low * high)
        labels = _leiden(graph, weights, resolution, seed)
        count = len(np.unique(labels))
        miss = (abs(count - target), count)  # of two equally near counts, the smaller
        if miss < best_miss:
            best, best_miss = labels, miss
        if count == target:
            break
        if count > target:
            high, high_is_a_guess = resolution, False
        else:
            low = resolution
            if high_is_a_guess and low > high / 2:  # no pass has given too many groups yet, so the target may lie above
                high *= 4
    return best


def group(
    vectors: np.ndarray,
    ids: list,
    k: int | None = None,
    max_groups: int = MAX_GROUPS,
    seed: int = DEFAULT_SEED,
    n_central: int = N_CENTRAL,
    n_spread: int = N_SPREAD,
    *,
    resolution: float | None = None,
    n_neighbors: int = DEFAULT_NEIGHBORS,
) -> list[Group]:
    """Cut the items into groups with Leiden, on a graph that joins each item to its nearest by cosine.

    ``k`` and ``max_groups`` are targets, not limits: Leiden gets as near as it can,
    and it never joins parts of the graph that have no edge between them. Finding the
    count takes several passes; ``resolution`` (higher gives more groups) takes one
    and is used as given, so it cannot be combined with ``k``.

    Pass any subset (its rows and its ids) to group a group again. The same
    input and seed always give the same groups with the same ids.
    """
    v = normalise(vectors)
    if len(ids) != len(v):
        raise ValueError("ids and vectors must have the same length")
    if not np.isfinite(v).all():
        raise ValueError("vectors must hold finite numbers only")
    if k is not None and resolution is not None:
        raise ValueError("pass k or resolution, not both")
    if k is not None and k < 1:
        raise ValueError("k must be at least 1")
    if resolution is not None and not (math.isfinite(resolution) and resolution >= 0):
        raise ValueError("resolution must be a finite number, 0 or higher")
    if n_neighbors < 1:
        raise ValueError("n_neighbors must be at least 1")
    if len(v) == 0:
        return []

    target = min(len(v), k or choose_k(len(v), max_groups))
    if len(v) == 1 or (resolution is None and target in (1, len(v))):
        labels = np.arange(len(v)) % target  # one group, or one for each item: no graph needed
    else:
        graph, weights = _knn_graph(v, n_neighbors)
        labels = _leiden_near(graph, weights, target, seed) if resolution is None else _leiden(graph, weights, resolution, seed)
    return _build(v, ids, labels, n_central, n_spread)


def group_from_labels(vectors: np.ndarray, ids: list, labels: np.ndarray, n_central: int = N_CENTRAL, n_spread: int = N_SPREAD) -> list[Group]:
    """Groups from any algorithm's output: one label per row. Same order and representatives as ``group``."""
    v, labels = normalise(vectors), np.asarray(labels)
    if not len(ids) == len(v) == len(labels):
        raise ValueError("ids, vectors and labels must have the same length")
    return _build(v, ids, labels, n_central, n_spread)


def drill(vectors: np.ndarray, ids: list, path: str, seed: int = DEFAULT_SEED) -> Group:
    """The group at a dotted path: "3.1" is group 1 of group 3. Group its members again for the next level."""
    v, found = normalise(vectors), None
    row_of = {item_id: n for n, item_id in enumerate(ids)}
    rows = list(range(len(ids)))
    for step in path.split("."):
        groups = group(v[rows], [ids[r] for r in rows], seed=seed)
        if not step.isdigit() or int(step) >= len(groups):
            raise ValueError(f"no group {step!r} in path {path!r}; this level has groups 0 to {len(groups) - 1}")
        found = groups[int(step)]
        rows = [row_of[i] for i in found.ids]
    return found


def _build(v: np.ndarray, ids: list, assigned: np.ndarray, n_central: int, n_spread: int) -> list[Group]:
    """Describe each cluster of the unit-length rows ``v``."""
    rows_by_cluster = [np.flatnonzero(assigned == c) for c in np.unique(assigned)]
    # largest first; ties broken by first member, so ids do not depend on the algorithm's own numbering
    rows_by_cluster = sorted(rows_by_cluster, key=lambda r: (-len(r), r[0]))

    groups = []
    for gid, rows in enumerate(rows_by_cluster):
        members = v[rows]
        centroid = members.mean(axis=0)
        centroid /= np.linalg.norm(centroid) or 1
        sims = members @ centroid
        central = np.argsort(-sims, kind="stable")[:n_central]
        spread = _spread(members, centroid, set(central.tolist()), n_spread)
        groups.append(
            Group(
                id=gid,
                ids=[ids[i] for i in rows],
                size=len(rows),
                centroid=centroid.astype(np.float32),
                cohesion=float(sims.mean()),
                central=[ids[rows[i]] for i in central],
                spread=[ids[rows[i]] for i in spread],
            )
        )
    return groups


def nearest_groups(groups: list[Group], n: int = 2) -> dict[int, list[tuple[int, float]]]:
    """For each group, the n closest other groups as (group id, cosine similarity of centroids)."""
    if len(groups) < 2:
        return {g.id: [] for g in groups}
    centroids = np.stack([g.centroid for g in groups])
    sims = centroids @ centroids.T
    np.fill_diagonal(sims, -np.inf)
    take = min(n, len(groups) - 1)
    order = np.argsort(-sims, axis=1, kind="stable")[:, :take]
    return {g.id: [(groups[j].id, float(sims[i, j])) for j in order[i]] for i, g in enumerate(groups)}
