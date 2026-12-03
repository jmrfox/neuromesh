"""Merge rules, ported from segment_merge.hpp."""

import numpy as np
import pytest

from neuromesh.partition.merge import (
    MergeOptions,
    SegmentInfo,
    UnionFind,
    compute_percentile,
    detect_soma,
    evaluate_merge,
    merge_segments,
)

from .conftest import CGAL_OUTPUT


def info(i, faces, sdf, nbrs):
    return SegmentInfo(i, faces, sdf, dict(sorted(nbrs.items())))


def test_percentile_matches_cpp_interpolation():
    assert compute_percentile([1, 2, 3, 4], 50) == 2.5
    assert compute_percentile([5], 80) == 5
    assert compute_percentile([], 80) == 0.0
    assert compute_percentile([0, 10], 80) == 8.0


def test_union_find():
    uf = UnionFind(5)
    uf.unite(0, 1)
    uf.unite(3, 4)
    uf.unite(1, 4)
    r = uf.roots()
    assert r[0] == r[1] == r[3] == r[4] != r[2]


def test_rules():
    opts = MergeOptions()
    soma = info(0, 5000, 0.9, {1: 40, 2: 10, 3: 5})
    spine = info(1, 40, 0.01, {0: 40})  # thin leaf -> kept
    tiny = info(2, 12, 0.5, {0: 10, 3: 3})  # artifact -> neighbour with most shared edges
    stub = info(3, 100, 0.95, {0: 5})  # thick small leaf -> leaf_stub
    by_id = {s.id: s for s in (soma, spine, tiny, stub)}
    thr = 0.5
    assert evaluate_merge(spine, by_id, opts, 0, thr) is None
    assert evaluate_merge(tiny, by_id, opts, 0, thr) == (2, 0)
    assert evaluate_merge(stub, by_id, opts, 0, thr) == (3, 0)
    assert evaluate_merge(soma, by_id, opts, 0, thr) is None


def test_bridge_prefers_non_soma_neighbour():
    opts = MergeOptions()
    soma = info(0, 5000, 0.9, {1: 20, 2: 30})
    bridge = info(1, 100, 0.3, {0: 20, 2: 15})
    dend = info(2, 3000, 0.3, {0: 30, 1: 15})
    by_id = {s.id: s for s in (soma, bridge, dend)}
    assert evaluate_merge(bridge, by_id, opts, 0, 0.1) == (1, 2)


def test_detect_soma_rules():
    big_thin = SegmentInfo(0, 9000, 0.1, {}, area=100.0)
    thick = SegmentInfo(1, 5000, 0.9, {}, area=80.0)
    assert detect_soma([big_thin, thick], "faces") == 0
    assert detect_soma([big_thin, thick], "thick_area") == 1


@pytest.mark.slow
def test_parity_with_cpp_merge_on_cgal_output():
    """CGAL's merge left its 91 segments unchanged (soma 2, threshold 0.030455)."""
    trimesh = pytest.importorskip("trimesh")
    from neuromesh.partition.io import read_sdf, read_seg
    from neuromesh.partition.topology import twin_halfedges

    base = CGAL_OUTPUT / "cell_wrapped_simplified_1cc"
    if not (base.with_suffix(".sdf")).exists():
        pytest.skip("neuromesh-cgal outputs not available")
    m = trimesh.load(base.with_suffix(".obj"), process=False)
    sdf = read_sdf(base.with_suffix(".sdf"), len(m.faces))
    seg = read_seg(str(base) + "_segmented.seg", len(m.faces))
    r = merge_segments(seg, sdf, twin_halfedges(m.faces), MergeOptions())
    assert (r.segments_before, r.segments_after, len(r.merges)) == (91, 91, 0)
    assert r.soma_segment == 2
    assert np.isclose(r.spine_sdf_threshold, 0.030455, atol=1e-6)


@pytest.mark.parametrize("dimple", [False, True])
def test_dent_leaf_merges_into_its_neighbour(dimple):
    """A leaf whose closed volume is not positive (a flat or concave patch) cannot be a
    compartment and joins its neighbour, even the soma; a bump of the same size stays."""
    import trimesh

    from neuromesh.partition.merge import build_part_graph
    from neuromesh.partition.topology import twin_halfedges

    m = trimesh.creation.icosphere(subdivisions=3)
    v = np.array(m.vertices)
    f = np.asarray(m.faces, dtype=np.int64)
    labels = (v[f].mean(axis=1)[:, 2] > 0.8).astype(np.int64)  # top cap = part 1
    if dimple:
        top = v[:, 2] > 0.8
        v[top, 2] = 1.6 - v[top, 2]  # reflect the cap through z = 0.8: a dimple
    areas = trimesh.Trimesh(v, f, process=False).area_faces
    sdf = np.full(len(f), 0.5)
    g = build_part_graph(v, f, twin_halfedges(f, len(v)), labels, 0, sdf, areas, min_faces=10)
    assert len(g.kinds) == (1 if dimple else 2)
    assert [r for _, _, r in g.report.merges] == (["dent"] if dimple else [])
