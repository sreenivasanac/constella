"""Leiden against MiniBatchKMeans on a real set of saved items. Costs nothing: it only reads vectors that already exist.

uv run --with leidenalg==0.12.0 --with igraph==1.0.0 --with scikit-network==0.33.5 \
    python experiments/clustering_bakeoff.py quality|timing <folder with vectors.npy and items.jsonl>

Aggregates go to stdout. Item ids of the niche groups go to <folder>/../clustering_niche.json, which is private and
must never enter the repository.
"""

import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(name, "1" if "timing" not in os.sys.argv else "8")

import hashlib
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from constella.core.groups import choose_k, group_from_labels, normalise

SEEDS = range(5)
TARGETS = (40, 120)
NEIGHBOURS = 15
NICHE_SIZE = (5, 60)
SAME_GROUP = 0.6  # Jaccard overlap at which a group in another seed counts as the same one
METHODS = ("kmeans", "kmeans_drill", "leidenalg", "sknetwork", "sknetwork_shuffled")


def knn_graph(v):
    """Undirected graph: each item joined to its 15 nearest by cosine, weighted by it."""
    from scipy.sparse import coo_matrix

    rows, cols, weights = [], [], []
    for start in range(0, len(v), 1000):
        sims = v[start : start + 1000] @ v.T
        sims[np.arange(len(sims)), np.arange(start, start + len(sims))] = -1
        near = np.argpartition(-sims, NEIGHBOURS, axis=1)[:, :NEIGHBOURS]
        rows.append(np.repeat(np.arange(start, start + len(sims)), NEIGHBOURS))
        cols.append(near.ravel())
        weights.append(np.take_along_axis(sims, near, axis=1).ravel())
    graph = coo_matrix((np.maximum(np.concatenate(weights), 1e-6), (np.concatenate(rows), np.concatenate(cols))), shape=(len(v), len(v))).tocsr()
    graph = graph.maximum(graph.T).tocsr()
    graph.sort_indices()
    return graph


def labels_of(groups, n):
    out = np.zeros(n, dtype=int)
    for g in groups:
        out[g.ids] = g.id
    return out


def kmeans_group(v, ids, k, seed):
    """What the library's group() did when this was measured; it uses Leiden since."""
    from sklearn.cluster import MiniBatchKMeans

    k = min(len(v), k)
    labels = np.zeros(len(v), dtype=int) if k == 1 else MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=3, batch_size=1024).fit_predict(normalise(v))
    return group_from_labels(v, ids, labels)


def run_kmeans(v, k, seed, drill=None):
    n = len(v)
    if not drill:
        return labels_of(kmeans_group(v, list(range(n)), k, seed), n)
    out, base = np.zeros(n, dtype=int), 0
    for g in kmeans_group(v, list(range(n)), TARGETS[0], seed):
        inner = kmeans_group(v[g.ids], g.ids, drill(g.size), seed)
        for child in inner:
            out[child.ids] = base + child.id
        base += len(inner)
    return out


def run_leiden(method, graph, resolution, seed):
    if method == "leidenalg":
        import igraph
        import leidenalg

        upper = graph.tocoo()
        keep = upper.row < upper.col
        g = igraph.Graph(n=graph.shape[0], edges=np.column_stack([upper.row[keep], upper.col[keep]]).tolist())
        part = leidenalg.find_partition(g, leidenalg.RBConfigurationVertexPartition, weights=upper.data[keep].tolist(), resolution_parameter=resolution, seed=seed)
        return np.array(part.membership)
    from sknetwork.clustering import Leiden

    return Leiden(resolution=resolution, random_state=seed, shuffle_nodes=method.endswith("shuffled")).fit_predict(graph.astype(np.float64))


def tune(method, graph, target):
    """The resolution whose group count at seed 0 is nearest the target."""
    low, high, best = 0.05, 60.0, None
    for _ in range(14):
        mid = (low * high) ** 0.5
        count = len(np.unique(run_leiden(method, graph, mid, 0)))
        if best is None or abs(count - target) < abs(best[1] - target):
            best = (mid, count)
        if count == target:
            break
        low, high = (mid, high) if count < target else (low, mid)
    return best[0]


def job(args):
    method, target, folder, graph = args
    v = normalise(np.load(Path(folder) / "vectors.npy"))
    n = len(v)
    if method.startswith("kmeans"):
        drill = {"kmeans": None, "kmeans_drill": lambda size: max(1, round(TARGETS[1] * size / n)), "kmeans_drill_native": choose_k}[method]
        runs = [run_kmeans(v, target, s, drill) for s in (*SEEDS, 0)]
        resolution = None
    else:
        resolution = tune(method, graph, target)
        runs = [run_leiden(method, graph, resolution, s) for s in (*SEEDS, 0)]
    groups = [group_from_labels(v, list(range(n)), r) for r in runs]
    from sklearn.metrics import adjusted_rand_score

    # Another view of stability that a fixed input order cannot flatter: leave out a random tenth, twice, and compare what both kept
    kept = [np.sort(np.random.default_rng(s).choice(n, int(n * 0.9), replace=False)) for s in (1, 2)]
    parts = []
    for rows in kept:
        labels = np.full(n, -1)
        labels[rows] = run_kmeans(v[rows], target, 0, drill) if method.startswith("kmeans") else run_leiden(method, knn_graph(v[rows]), resolution, 0)
        parts.append(labels)
    both = (parts[0] >= 0) & (parts[1] >= 0)
    pairs = [adjusted_rand_score(a, b) for a, b in itertools.combinations(runs[:5], 2)]
    return {
        "method": method, "target": target, "resolution": resolution,
        "groups": [len(g) for g in groups[:5]],
        "cohesion": float(np.mean([sum(g.cohesion * g.size for g in gs) / n for gs in groups[:5]])),
        "stability": float(np.mean(pairs)),
        "stability_leave_out": float(adjusted_rand_score(parts[0][both], parts[1][both])),
        "repeats": bool((runs[0] == runs[5]).all()),
        "digest": hashlib.sha256(json.dumps([g.ids for g in groups[0]]).encode()).hexdigest()[:16],
        "largest": groups[0][0].size,
        "_groups": [[(g.ids, g.cohesion) for g in gs] for gs in groups[:5]],
    }


def niche(result, bar):
    """Groups of 5 to 60 items, tighter than the bar, that come back in at least 4 of the 5 seeds."""
    per_seed = []
    for gs in result["_groups"]:
        others = [[set(ids) for ids, _ in o] for o in result["_groups"] if o is not gs]
        found = []
        for ids, cohesion in gs:
            if NICHE_SIZE[0] <= len(ids) <= NICHE_SIZE[1] and cohesion > bar:
                me = set(ids)
                again = sum(any(len(me & o) / len(me | o) >= SAME_GROUP for o in other) for other in others)
                if again >= 3:
                    found.append(ids)
        per_seed.append(found)
    return per_seed


def quality(folder):
    v = normalise(np.load(folder / "vectors.npy"))
    graph = knn_graph(v)
    jobs = [(m, t, str(folder), None if m.startswith("kmeans") else graph) for m in METHODS for t in TARGETS if not (m == "kmeans_drill" and t == 40)]
    jobs += [("kmeans_drill_native", 1000, str(folder), None)]
    with ProcessPoolExecutor(9, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(job, jobs))
        # the same seed again in other processes: a result that depends on the process does not repeat
        again = [r["digest"] for r in pool.map(job, jobs)] if "--twice" in sys.argv else [r["digest"] for r in results]
    private = {}
    for r, digest in zip(results, again):
        r["repeats"] = r["repeats"] and digest == r["digest"]
        # one bar per group count, shared by every method, because small groups are always tighter than large ones
        bar = float(np.median([c for o in results if o["target"] == r["target"] for gs in o["_groups"] for _, c in gs]))
        found = niche(r, bar)
        r["small_tight"] = [sum(NICHE_SIZE[0] <= len(ids) <= NICHE_SIZE[1] and c > bar for ids, c in gs) for gs in r["_groups"]]
        r["niche"], r["bar"] = [len(f) for f in found], bar
        private[f"{r['method']}:{r['target']}"] = found[0]
        print(json.dumps({k: x for k, x in r.items() if not k.startswith("_")}))
    ids = [json.loads(line)["id"] for line in (folder / "items.jsonl").open()]
    out = folder.parent / "clustering_niche.json"
    out.write_text(json.dumps({k: [[ids[i] for i in g] for g in gs] for k, gs in private.items()}))
    out.chmod(0o600)


def timing(folder):
    v = normalise(np.load(folder / "vectors.npy"))
    rng = np.random.default_rng(0)
    noise = rng.normal(size=(30_000, v.shape[1])).astype(np.float32)
    big = normalise(v[rng.integers(0, len(v), 30_000)] + 0.3 * normalise(noise))
    for name, data in (("real", v), ("resampled", big)):
        started = time.perf_counter()
        graph = knn_graph(data)
        built = time.perf_counter() - started
        for method in ("kmeans", "leidenalg", "sknetwork"):
            for target in TARGETS:
                resolution = None if method == "kmeans" else tune(method, graph, target)
                started = time.perf_counter()
                labels = run_kmeans(data, target, 0) if method == "kmeans" else run_leiden(method, graph, resolution, 0)
                took = time.perf_counter() - started
                print(json.dumps({"data": name, "n": len(data), "method": method, "groups": int(len(np.unique(labels))), "graph_s": 0 if method == "kmeans" else round(built, 2), "cluster_s": round(took, 2)}), flush=True)


if __name__ == "__main__":
    {"quality": quality, "timing": timing}[sys.argv[1]](Path(sys.argv[2]).expanduser())
