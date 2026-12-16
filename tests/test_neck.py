"""D-30: a spine starts at its neck.  A flat plate under a spine goes to the parent; an ordinary
spine (a thick foot, a tapering tip) keeps its base."""

import numpy as np
import pytest


def _soma_spine(foot_radius, foot_height):
    """A neuron with one spine on the soma (+z) on a cylindrical foot, segmented by hand:
    soma, two dendrites and the whole spine (foot, neck and head) as one part."""
    pytest.importorskip("manifold3d")
    from neuromesh.partition.synthetic import make_synthetic_neuron

    syn = make_synthetic_neuron(spine_positions=(), soma_spines=((0.0, 0.0, foot_radius, foot_height),))
    spec = syn.spines[0]
    c = syn.mesh.triangles_center
    rho_x = np.linalg.norm(c[:, 1:], axis=1)
    seg = np.zeros(len(c), dtype=np.int64)
    seg[(c[:, 0] > 0.95 * syn.soma_radius) & (rho_x < 1.05 * syn.dendrite_radius)] = 1
    seg[(c[:, 0] < -0.95 * syn.soma_radius) & (rho_x < 1.05 * syn.dendrite_radius)] = 2
    t = c @ spec.axis - syn.soma_radius
    seg[t > 0] = 3
    return syn, spec, seg


def _graph(syn, seg, **kw):
    from neuromesh.partition.merge import KindRule, build_part_graph
    from neuromesh.partition.topology import twin_halfedges

    m = syn.mesh
    f = np.asarray(m.faces, dtype=np.int64)
    v = np.asarray(m.vertices)
    kw.setdefault("spine_max_area_fraction", 0.1)  # the synthetic soma is small: a wide plate is 2.5% of the cell
    return build_part_graph(v, f, twin_halfedges(f, len(v)), seg, 0, np.full(len(f), 0.5), m.area_faces,
                            rule=KindRule(**kw), min_faces=10)


def _spine_faces(syn, g):
    (sp,) = [i for i, k in enumerate(g.kinds) if k == "spine"]
    return sp, g.labels == sp


def test_plate_goes_to_the_parent():
    """A spine standing on a wide, flat plate (radius 2, 0.3 high; the neck is 0.2 wide): the plate
    joins the soma, the neck and head stay one spine, and the move is logged."""
    syn, spec, seg = _soma_spine(2.0, 0.3)
    g = _graph(syn, seg)
    sp, sel = _spine_faces(syn, g)
    t = syn.mesh.triangles_center @ spec.axis - syn.soma_radius
    plate = (t > 0) & (t < spec.foot_height - 0.05) & (np.linalg.norm(
        syn.mesh.triangles_center - spec.axis * (syn.soma_radius + t)[:, None], axis=1) > 3 * spec.neck_radius)
    assert plate.any()
    assert (g.labels[plate] == 0).mean() > 0.95  # the plate is soma now
    assert sel[t > spec.foot_height + spec.neck_length].all()  # the head is spine
    assert g.parent[sp] == 0
    (case,) = [c for c in g.report.cases if c["kind"] == "neck_moved"]
    assert case["ratio"] < 0.25 and case["share_moved"] > 0.5
    assert sorted(case["parts"]) == [0, sp]
    assert g.small_spine_faces[plate].all()  # covered by the no_tunnel_moved check


def test_ordinary_spine_is_unchanged():
    """A spine on a tall foot (D-15: as high as it is wide) keeps its foot; so does one with almost no
    foot (its neck is its base, and the head's round tip tapers to a point, which is not a neck)."""
    for foot in ((0.8, 1.2), (0.25, 0.1)):
        syn, spec, seg = _soma_spine(*foot)
        on = _graph(syn, seg)
        off = _graph(syn, seg, spine_neck_ratio=0)
        assert np.array_equal(on.labels, off.labels), foot
        assert not [c for c in on.report.cases if c["kind"] == "neck_moved"]


def test_wide_tall_foot_is_kept():
    """A foot as wide as the plate but standing 1.5 high has a narrow neck on top, yet it stands up
    off the soma: it stays in the spine, logged as neck_kept with the reason."""
    syn, spec, seg = _soma_spine(2.0, 1.5)
    on = _graph(syn, seg)
    assert np.array_equal(on.labels, _graph(syn, seg, spine_neck_ratio=0).labels)
    (case,) = [c for c in on.report.cases if c["kind"].startswith("neck_")]
    assert case["kind"] == "neck_kept" and "stands up" in case["reason"] and case["ratio"] < 0.25


def test_off_changes_nothing():
    """0 turns the rule off: the plate stays in the spine and nothing is logged."""
    syn, spec, seg = _soma_spine(2.0, 0.3)
    g = _graph(syn, seg, spine_neck_ratio=0)
    sp, sel = _spine_faces(syn, g)
    t = syn.mesh.triangles_center @ spec.axis - syn.soma_radius
    assert sel[t > 0.05].all()
    assert not [c for c in g.report.cases if c["kind"].startswith("neck_")]


def test_ring_lengths_of_a_cylinder():
    """The ring length at each walking distance up an open cylinder is its circumference."""
    from neuromesh.partition.neck import ring_lengths, walking_distance

    import trimesh

    m = trimesh.creation.cylinder(radius=1.0, height=4.0, sections=64)
    v, f = np.asarray(m.vertices), np.asarray(m.faces)
    side = np.abs(m.face_normals[:, 2]) < 0.5
    fs = f[side]
    bottom = np.unique(fs)[v[np.unique(fs), 2] < -1.99]
    d = walking_distance(v, fs, bottom)
    rings = ring_lengths(v, fs, d, np.array([1.0, 2.0, 3.0]))
    assert np.allclose(rings, 2 * np.pi, rtol=0.01)
