import json
import subprocess
import sys

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from constella.core import groups as module
from constella.core.groups import choose_k, drill, group, group_from_labels, nearest_groups


def described(groups):
    return [(g.id, g.ids, g.central, g.spread) for g in groups]


def assert_partition(groups, ids):
    """What holds for any input: each id in one group, largest first, and numbers a host can use."""
    assert sorted(i for g in groups for i in g.ids) == sorted(ids)
    assert [g.id for g in groups] == list(range(len(groups)))
    assert [g.size for g in groups] == sorted((len(g.ids) for g in groups), reverse=True)
    for g in groups:
        norm = np.linalg.norm(g.centroid)
        assert np.isfinite(g.cohesion) and g.centroid.dtype == np.float32 and (norm == 0 or abs(norm - 1) < 1e-5)


def test_every_item_in_exactly_one_group(blobs):
    vectors, ids = blobs
    groups = group(vectors, ids, k=3)
    assert sorted(i for g in groups for i in g.ids) == sorted(ids)
    assert [g.size for g in groups] == [40, 40, 40]
    assert all(0.9 < g.cohesion <= 1.0 for g in groups)
    assert all(abs(np.linalg.norm(g.centroid) - 1) < 1e-5 for g in groups)


def test_deterministic(blobs):
    vectors, ids = blobs
    assert described(group(vectors, ids)) == described(group(vectors, ids))


def test_representatives_come_from_the_group(blobs):
    vectors, ids = blobs
    for g in group(vectors, ids, k=3):
        assert len(g.central) == 3 and len(g.spread) == 2
        assert set(g.central) | set(g.spread) <= set(g.ids)
        assert not set(g.central) & set(g.spread)


def test_recursion_on_a_subset(blobs):
    vectors, ids = blobs
    first = group(vectors, ids, k=3)[0]
    rows = [ids.index(i) for i in first.ids]
    second = group(vectors[rows], first.ids, k=4)
    assert sorted(i for g in second for i in g.ids) == sorted(first.ids)
    assert len(second) == 4


def test_k_comes_from_the_budget():
    assert choose_k(30_000) == 40
    assert choose_k(100) == 13
    assert choose_k(3) == 1


def test_small_inputs_and_bad_types(blobs):
    vectors, ids = blobs
    assert group(vectors[:0], []) == []
    assert group(vectors[:1], ids[:1])[0].ids == ids[:1]
    assert len(group(vectors[:2], ids[:2], k=5)) <= 2
    with pytest.raises(TypeError):
        group(vectors.tolist(), ids)


def test_nearest_groups(blobs):
    vectors, ids = blobs
    groups = group(vectors, ids, k=3)
    near = nearest_groups(groups, n=2)
    assert set(near) == {0, 1, 2}
    assert all(len(v) == 2 and g not in [j for j, _ in v] for g, v in near.items())


def test_a_path_reaches_the_same_group_as_grouping_twice(blobs):
    vectors, ids = blobs
    first = group(vectors, ids)[1]
    rows = [ids.index(i) for i in first.ids]
    assert drill(vectors, ids, "1.0").ids == group(vectors[rows], first.ids)[0].ids
    with pytest.raises(ValueError, match="no group"):
        drill(vectors, ids, "99")


def test_groups_from_another_algorithm(blobs):
    vectors, ids = blobs
    labels = np.array([7] * 10 + [2] * 70 + [-1] * 40)
    groups = group_from_labels(vectors, ids, labels)
    assert [(g.id, g.size, g.ids[0]) for g in groups] == [(0, 70, "i10"), (1, 40, "i80"), (2, 10, "i0")]


def random_vectors(n, dims=8, seed=0):
    return np.random.default_rng(seed).standard_normal((n, dims)).astype(np.float32), [f"r{i}" for i in range(n)]


@pytest.mark.parametrize("n", [2, 5, 15, 16, 17])
def test_sets_no_larger_than_the_neighbourhood(n):
    vectors, ids = random_vectors(n)
    for kwargs in ({}, {"k": 2}, {"resolution": 1.0}, {"resolution": 1.0, "n_neighbors": 1}):
        assert_partition(group(vectors, ids, **kwargs), ids)


def test_one_group_and_one_group_each_need_no_graph(monkeypatch):
    monkeypatch.setattr(module, "_knn_graph", lambda *a: pytest.fail("built a graph"))
    vectors, ids = random_vectors(20)
    assert [g.ids for g in group(vectors, ids, k=1)] == [ids]
    for k in (20, 25):
        assert [g.ids for g in group(vectors, ids, k=k)] == [[i] for i in ids]
    assert [g.ids for g in group(vectors[:1], ids[:1], resolution=2.0)] == [ids[:1]]


def test_an_explicit_resolution_is_used_as_given(blobs, monkeypatch):
    vectors, ids = blobs
    asked, real = [], module._leiden
    monkeypatch.setattr(module, "_leiden", lambda graph, weights, resolution, seed: asked.append(resolution) or real(graph, weights, resolution, seed))
    assert [g.size for g in group(vectors, ids, resolution=0.1)] == [40, 40, 40]
    assert len(group(vectors, ids, resolution=8.0)) > 3
    # 6 items would be one group by the budget; the resolution still decides
    assert len(group(vectors[[0, 1, 2, 40, 41, 42]], ids[:6], resolution=1.5)) == 2
    assert asked == [0.1, 8.0, 1.5]


def test_the_group_count_is_a_target(blobs):
    vectors, ids = blobs
    # three topics with no edge between them: two groups are asked for and three is as near as Leiden gets
    assert [g.size for g in group(vectors, ids, k=2)] == [40, 40, 40]


def test_the_search_builds_one_graph_and_keeps_the_nearest_count(monkeypatch):
    """4 is never reached, and of the equally near 5 and 3 the smaller wins."""
    vectors, ids = random_vectors(30)
    counts, built, real = iter([1, 5, 3, *[5, 3] * 10]), [], module._knn_graph
    monkeypatch.setattr(module, "_knn_graph", lambda *a: built.append(1) or real(*a))
    monkeypatch.setattr(module, "_leiden", lambda *a: np.arange(30) % next(counts))
    assert len(group(vectors, ids, k=4)) == 3
    assert len(built) == 1


def test_the_search_stops_at_the_count_it_was_asked_for(monkeypatch):
    vectors, ids = random_vectors(30)
    counts = iter([1, 5, 4])  # a fourth pass would raise StopIteration
    monkeypatch.setattr(module, "_leiden", lambda *a: np.arange(30) % next(counts))
    assert len(group(vectors, ids, k=4)) == 4


def test_a_high_count_is_not_cut_off_by_the_search_range():
    vectors, ids = random_vectors(1500)
    assert abs(len(group(vectors, ids, k=1000)) - 1000) <= 20
    # pairs with no edge between them part only at a resolution of about 200: 200 groups is nearer to 190 than 100
    pairs = np.repeat(np.eye(100, dtype=np.float32), 2, axis=0)
    assert len(group(pairs, list(range(200)), k=190, n_neighbors=1)) == 200


def test_the_seed_decides_between_equally_good_cuts():
    vectors, ids = random_vectors(300)
    by_seed = [described(group(vectors, ids, resolution=1.0, seed=seed)) for seed in range(4)]
    assert by_seed == [described(group(vectors, ids, resolution=1.0, seed=seed)) for seed in range(4)]
    assert any(other != by_seed[0] for other in by_seed)


def test_the_graph_joins_each_item_to_its_nearest(monkeypatch):
    monkeypatch.setattr(module, "KNN_BLOCK_ROWS", 7)  # several blocks
    vectors = module.normalise(random_vectors(40)[0])
    graph, weights = module._knn_graph(vectors, 3)
    expected, rows = {}, vectors.tolist()
    for i, row in enumerate(rows):
        sims = {j: sum(a * b for a, b in zip(row, other)) for j, other in enumerate(rows) if j != i}
        for j in sorted(sims, key=sims.get)[-3:]:
            expected[min(i, j), max(i, j)] = max(sims[j], 1e-6)
    assert not graph.is_directed() and graph.vcount() == 40
    assert graph.get_edgelist() == sorted(expected)
    assert weights == pytest.approx([expected[e] for e in sorted(expected)], abs=1e-6)


def test_opposite_vectors_part():
    rng = np.random.default_rng(0)
    side = np.eye(1, 8) + 0.05 * rng.standard_normal((10, 8))
    vectors, ids = np.concatenate([side, -side]).astype(np.float32), list(range(20))
    # 15 neighbours reach past the 9 on an item's own side, so the graph has edges of negative similarity
    assert min(module._knn_graph(module.normalise(vectors), 15)[1]) == module.MIN_EDGE_WEIGHT
    assert [g.ids for g in group(vectors, ids, k=2)] == [ids[:10], ids[10:]]


@pytest.mark.parametrize("vectors", [np.zeros((20, 4)), np.ones((20, 4)), np.concatenate([np.zeros((5, 4)), np.eye(15, 4)])], ids=["zero", "identical", "some zero"])
def test_vectors_without_a_direction_or_a_difference(vectors):
    ids = list(range(20))
    for kwargs in ({}, {"k": 3}, {"resolution": 1.0}):
        groups = group(vectors, ids, **kwargs)
        assert_partition(groups, ids)
        assert described(groups) == described(group(vectors, ids, **kwargs))


@given(st.integers(0, 40), st.integers(1, 6), st.integers(0, 2**32 - 1), st.one_of(st.none(), st.integers(1, 50)), st.integers(1, 20), st.integers(0, 5))
def test_any_input_is_partitioned(n, dims, data_seed, k, n_neighbors, seed):
    vectors, ids = random_vectors(n, dims, data_seed)
    vectors = np.round(vectors)  # zero rows, equal rows and ties
    groups = group(vectors, ids, k=k, seed=seed, n_neighbors=n_neighbors)
    assert_partition(groups, ids)
    assert described(groups) == described(group(vectors, ids, k=k, seed=seed, n_neighbors=n_neighbors))


@pytest.mark.parametrize("kwargs", [{"k": 0}, {"k": -1}, {"resolution": -1.0}, {"resolution": float("nan")}, {"resolution": float("inf")}, {"n_neighbors": 0}, {"k": 3, "resolution": 1.0}])
def test_bad_settings_are_refused(blobs, kwargs):
    with pytest.raises(ValueError):
        group(*blobs, **kwargs)


def test_bad_vectors_are_refused(blobs):
    vectors, ids = blobs
    with pytest.raises(ValueError, match="same length"):
        group(vectors, ids[:-1])
    vectors[3, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        group(vectors, ids)


def test_drilling_to_small_groups():
    vectors, ids = random_vectors(200)
    path, found = "0", drill(vectors, ids, "0")
    while found.size > module.ITEMS_PER_GROUP:
        path, before = f"{path}.0", found
        found = drill(vectors, ids, path)
        assert set(found.ids) < set(before.ids)
    assert path.count(".") >= 1
    assert drill(vectors, ids, f"{path}.0").ids == found.ids  # few enough to stay one group


IN_A_FRESH_PROCESS = """
import json, sys
import numpy as np
from constella.core import group
rng = np.random.default_rng(0)
vectors = rng.standard_normal((600, 12)).astype(np.float32)  # no topics, so any difference between runs shows
groups = group(vectors, list(range(600)), seed=3)
print(json.dumps({"groups": [[g.id, g.ids, g.central, g.spread] for g in groups], "modules": sorted(sys.modules)}))
"""


def test_two_processes_agree_and_load_nothing_they_should_not():
    a, b = (json.loads(subprocess.run([sys.executable, "-c", IN_A_FRESH_PROCESS], capture_output=True, text=True, check=True).stdout) for _ in range(2))
    assert len(a["groups"]) > 1 and a["groups"] == b["groups"]
    loaded = set(a["modules"])
    assert "leidenalg" in loaded
    assert not loaded & {"httpx", "httpcore", "sqlite3", "sklearn.cluster"}
    assert not {m for m in loaded if m.startswith("constella.") and m.split(".")[1] != "core"}
