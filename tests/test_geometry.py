import itertools

import numpy as np
import pytest
import trimesh

from neuromesh.partition.polygon import fit_plane, newell_normal, triangulate_loop
from neuromesh.partition.segment import _energy, alpha_expansion
from neuromesh.partition.topology import (
    NonSimpleLoopError,
    boundary_loops,
    halfedges,
    label_components,
    trace_loops,
    twin_halfedges,
)


def test_twin_halfedges_closed_mesh():
    m = trimesh.creation.icosphere(1)
    twin = twin_halfedges(m.faces)
    assert (twin >= 0).all()
    assert np.array_equal(twin[twin], np.arange(len(twin)))
    src, tgt = halfedges(m.faces)
    assert np.array_equal(src[twin], tgt)


def test_boundary_loop_of_open_cylinder():
    m = trimesh.creation.cylinder(radius=1, height=2, sections=12)
    # drop the end caps: faces whose normal is along z
    side = np.abs(m.face_normals[:, 2]) < 0.5
    loops = boundary_loops(m.faces[side])
    assert len(loops) == 2
    assert sorted(len(l.vertices) for l in loops) == [12, 12]


def test_trace_loops_detects_pinch():
    # Two triangles touching at one vertex: boundary visits vertex 0 twice.
    faces = np.array([[0, 1, 2], [0, 3, 4]])
    src, tgt = halfedges(faces)
    with pytest.raises(NonSimpleLoopError):
        trace_loops(np.arange(6), src, tgt)


def test_label_components_splits_pieces():
    m = trimesh.creation.icosphere(2)
    twin = twin_halfedges(m.faces)
    labels = (m.triangles_center[:, 2] > 0.5).astype(int) | (m.triangles_center[:, 2] < -0.5).astype(int)
    n, comp = label_components(twin, labels)
    assert n == 3  # two polar caps with label 1, the band with label 0


def test_triangulate_square_follows_loop_direction():
    sq = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
    tri = triangulate_loop(sq)
    assert tri.method == "earcut" and len(tri.triangles) == 2
    for t in tri.triangles:
        a, b, c = sq[t]
        assert np.cross(b - a, c - a)[2] > 0  # same turning direction as the loop


def test_triangulate_nonconvex_polygon():
    poly = np.array([[0, 0, 0], [4, 0, 0], [4, 4, 0], [2, 1, 0], [0, 4, 0]], dtype=float)
    tri = triangulate_loop(poly)
    assert tri.method == "earcut"
    area = sum(0.5 * np.cross(poly[b] - poly[a], poly[c] - poly[a])[2] for a, b, c in tri.triangles)
    assert np.isclose(area, newell_normal(poly)[2])


def test_self_intersecting_projection_falls_back_to_fan():
    bowtie = np.array([[0, 0, 0], [1, 1, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    tri = triangulate_loop(bowtie)
    assert tri.method == "fan" and tri.center is not None


def test_fit_plane():
    rng = np.random.default_rng(0)
    p = np.c_[rng.normal(size=(100, 2)), np.zeros(100)]
    fit = fit_plane(p, orient_like=np.array([0, 0, -1.0]))
    assert np.allclose(fit.normal, [0, 0, -1]) and fit.rms < 1e-12


def test_alpha_expansion_matches_brute_force():
    rng = np.random.default_rng(3)
    n, k = 7, 3
    data = rng.uniform(0, 3, size=(n, k))
    fa = np.array([0, 1, 2, 3, 4, 5, 0, 2])
    fb = np.array([1, 2, 3, 4, 5, 6, 3, 6])
    w = rng.uniform(0.1, 2, size=len(fa))
    labels, energy = alpha_expansion(data, fa, fb, w, np.argmax(-data, axis=1))
    best = min(_energy(np.array(l), data, fa, fb, w) for l in itertools.product(range(k), repeat=n))
    # alpha-expansion is within a factor 2 of the optimum for Potts; on tiny graphs it is usually exact
    assert energy <= 2 * best + 1e-9
    assert np.isclose(energy, _energy(labels, data, fa, fb, w))
