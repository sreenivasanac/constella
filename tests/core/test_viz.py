import numpy as np

from constella.core.groups import Group
from constella.viz import _sample_rows


def _group(gid: int, member_ids: list[str]) -> Group:
    return Group(id=gid, ids=member_ids, size=len(member_ids), centroid=np.zeros(2, dtype=np.float32), cohesion=1.0, central=[], spread=[])


def test_sample_rows_stratifies_deterministically_and_caps_total():
    groups = [_group(0, ["a0", "a1", "a2", "a3", "a4", "a5"]), _group(1, ["b0", "b1", "b2", "b3"]), _group(2, ["c0"])]
    ids = [i for g in groups for i in g.ids]
    chosen, group_pos = _sample_rows(ids, groups, max_points=6)
    assert len(chosen) == 6
    assert len(set(chosen)) == 6
    assert sum(len(v) for v in group_pos.values()) == 6
    assert all(len(group_pos[g.id]) >= 1 for g in groups)  # every non-empty group keeps at least 1 point
    assert _sample_rows(ids, groups, max_points=6) == (chosen, group_pos)


def test_sample_rows_handles_more_groups_than_max_points():
    groups = [_group(i, [f"x{i}", f"y{i}"] if i < 2 else [f"x{i}"]) for i in range(6)]
    ids = [i for g in groups for i in g.ids]
    chosen, group_pos = _sample_rows(ids, groups, max_points=4)
    assert len(chosen) == 4
    assert len(group_pos) == 4
    assert set(group_pos) == {0, 1, 2, 3}
