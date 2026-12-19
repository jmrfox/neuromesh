"""D-30: a spine starts at its neck.  A flat plate under a spine goes to the parent; an ordinary
spine (a thick foot, a tapering tip) keeps its base.  D-33: only a flat base moves."""

import numpy as np
import pytest


def _soma_spine(foot_radius, foot_height, extra=(), **kw):
    """A neuron with one spine on the soma (+z) on a cylindrical foot, segmented by hand:
    soma, two dendrites and the whole spine (foot, neck and head, and any ``extra`` soma
    spines standing on the foot) as one part."""
    pytest.importorskip("manifold3d")
    from neuromesh.partition.synthetic import make_synthetic_neuron

    syn = make_synthetic_neuron(spine_positions=(), soma_spines=((0.0, 0.0, foot_radius, foot_height), *extra),
                                **kw)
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
    guide = {k: kw.pop(k) for k in ("seed_section", "section_kinds") if k in kw}
    kw.setdefault("spine_max_area_fraction", 0.1)  # the synthetic soma is small: a wide plate is 2.5% of the cell
    return build_part_graph(v, f, twin_halfedges(f, len(v)), seg, 0, np.full(len(f), 0.5), m.area_faces,
                            rule=KindRule(**kw), min_faces=10, **guide)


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
    assert case["ratio"] < 0.25 and case["share_moved"] > 0.5 and case["height"] < 0.25
    assert sorted(case["parts"]) == [0, sp]
    assert g.small_spine_faces[plate].all()  # covered by the no_tunnel_moved check


def test_ordinary_spine_is_unchanged():
    """A spine on a tall foot (D-15: as high as it is wide) keeps its foot; so does one with almost no
    foot (its neck is its base, and the head's round tip tapers to a point, which is not a neck)."""
    for foot in ((0.8, 1.2), (0.25, 0.1)):
        syn, _spec, seg = _soma_spine(*foot)
        on = _graph(syn, seg)
        off = _graph(syn, seg, spine_neck_ratio=0)
        assert np.array_equal(on.labels, off.labels), foot
        assert not [c for c in on.report.cases if c["kind"] == "neck_moved"]


@pytest.mark.parametrize("height, moved", [(0.3, True), (0.9, False), (1.2, False), (1.5, False)])
def test_only_a_flat_base_moves(height, moved):
    """D-33: a foot of radius 2 under a narrow neck moves only when it is flat (0.3 high).  Low but
    real feet (0.9 high, about a quarter as high as wide) and taller ones stay with their spine,
    logged as neck_kept with their height.  The line falls between heights 0.3 and 0.9."""
    syn, _spec, seg = _soma_spine(2.0, height)
    on = _graph(syn, seg)
    (case,) = [c for c in on.report.cases if c["kind"].startswith("neck_")]
    assert case["ratio"] < 0.25
    if moved:
        assert case["kind"] == "neck_moved" and case["height"] < 0.2
    else:
        assert case["kind"] == "neck_kept" and "stands up" in case["reason"] and case["height"] > 0.35
        assert np.array_equal(on.labels, _graph(syn, seg, spine_neck_ratio=0).labels)


# a second spine standing on the plate, 15 degrees off the first; big heads so each widens past its neck
_TWO_HEADS = dict(extra=((15.0, 0.0, 0.25, 0.5),), head_radius=0.8)


def test_second_head_beyond_the_neck_keeps_the_base():
    """A second spine on the plate, with no points, is big enough to be a spine of its own: giving
    it to the soma with the plate would lose it, so the base stays and the reason is logged."""
    syn, _spec, seg = _soma_spine(2.0, 0.3, **_TWO_HEADS)
    on = _graph(syn, seg)
    (case,) = [c for c in on.report.cases if c["kind"].startswith("neck_")]
    assert case["kind"] == "neck_kept" and "big enough" in case["reason"]
    assert np.array_equal(on.labels, _graph(syn, seg, spine_neck_ratio=0).labels)


def _seeds(syn, seg, *centres):
    """D-21: one annotated face (section 0, a spine) nearest each of ``centres``."""
    c = syn.mesh.triangles_center
    s = np.full(len(c), -1, dtype=np.int64)
    for p in centres:
        s[np.argmin(np.linalg.norm(c - p, axis=1) + 1e9 * (seg != 3))] = 0
    return dict(seed_section=s, section_kinds=["spine"])


def test_points_on_two_heads_keep_the_base():
    """With a labelled point on each head, both pieces beyond the neck hold the spine's points:
    moving the base would split the spine in two, so it stays (logged)."""
    syn, _spec, seg = _soma_spine(2.0, 0.3, **_TWO_HEADS)
    tops = [s.base + s.axis * (s.neck_length + 1.6 * s.head_radius) for s in syn.spines]
    on = _graph(syn, seg, **_seeds(syn, seg, *tops))
    (case,) = [c for c in on.report.cases if c["kind"].startswith("neck_")]
    assert case["kind"] == "neck_kept" and "more than one piece" in case["reason"]


def test_point_on_the_plate_keeps_it():
    """A labelled point of the spine on the plate itself: the neck is only looked for before the
    nearest point, so the plate stays in the spine."""
    syn, spec, seg = _soma_spine(2.0, 0.3)
    top = spec.base + spec.axis * (spec.neck_length + 1.6 * spec.head_radius)
    on_plate = spec.base + np.array([1.5, 0.0, 0.0])
    g = _graph(syn, seg, **_seeds(syn, seg, top, on_plate))
    assert not [c for c in g.report.cases if c["kind"] == "neck_moved"]
    assert np.array_equal(g.labels, _graph(syn, seg, spine_neck_ratio=0, **_seeds(syn, seg, top, on_plate)).labels)


def test_tunnel_guard_keeps_the_base(monkeypatch):
    """A base whose move would raise the tunnel count of the parent's surface stays (D-9).  The genus
    count is stubbed: one more tunnel for any patch holding the plate's top."""
    import neuromesh.partition.merge as M

    real = M.patch_genus
    syn, _spec, seg = _soma_spine(2.0, 0.3)
    v = np.asarray(syn.mesh.vertices)
    rho = np.linalg.norm(v[:, :2], axis=1)
    top = np.flatnonzero((v[:, 2] > syn.soma_radius + 0.2) & (rho > 1.0) & (rho < 1.8))
    assert len(top)
    monkeypatch.setattr(M, "patch_genus", lambda f: real(f) + int(np.isin(top, f).any()))
    on = _graph(syn, seg)
    (case,) = [c for c in on.report.cases if c["kind"].startswith("neck_")]
    assert case["kind"] == "neck_kept" and "tunnel" in case["reason"]


def test_cli_rejects_bad_neck_ratio(tmp_path, capsys):
    from neuromesh.partition.cli import main

    for bad in ("-0.1", "1", "nan"):
        code = main(["--input", str(tmp_path / "x.obj"), "--output-dir", str(tmp_path / "out"),
                     "--spine-neck-ratio", bad])
        assert code == 2
        assert "--spine-neck-ratio" in capsys.readouterr().err


def test_off_changes_nothing():
    """0 turns the rule off: the plate stays in the spine and nothing is logged."""
    syn, spec, seg = _soma_spine(2.0, 0.3)
    g = _graph(syn, seg, spine_neck_ratio=0)
    _sp, sel = _spine_faces(syn, g)
    t = syn.mesh.triangles_center @ spec.axis - syn.soma_radius
    assert sel[t > 0.05].all()
    assert not [c for c in g.report.cases if c["kind"].startswith("neck_")]


def test_ring_lengths_of_a_cylinder():
    """The ring length at each walking distance up an open cylinder is its circumference."""
    import trimesh

    from neuromesh.partition.neck import ring_lengths, walking_distance

    m = trimesh.creation.cylinder(radius=1.0, height=4.0, sections=64)
    v, f = np.asarray(m.vertices), np.asarray(m.faces)
    side = np.abs(m.face_normals[:, 2]) < 0.5
    fs = f[side]
    bottom = np.unique(fs)[v[np.unique(fs), 2] < -1.99]
    d = walking_distance(v, fs, bottom)
    rings = ring_lengths(v, fs, d, np.array([1.0, 2.0, 3.0]))
    assert np.allclose(rings, 2 * np.pi, rtol=0.01)
