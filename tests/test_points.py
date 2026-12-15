"""Point guidance (D-21): labelled points decide the parts."""

import csv
import json

import numpy as np
import pytest

from neuromesh.partition import check_output_dir, partition_mesh
from neuromesh.partition import points as PT
from neuromesh.partition.checks import check_partition
from neuromesh.partition.cli import main
from neuromesh.partition.io import write_sdf

OFF = 0.08  # points sit this far outside the membrane, as synapse marks do
# Tie distance in the synthetic neuron's units (the default is half a slice of the real stack).
SMALL = dict(point_tie_distance=0.2)


def _rows(neuron):
    """(object name, xyz) for soma, both dendrites and every spine head of the synthetic neuron."""
    rows = []
    r = neuron.soma_radius + OFF
    for d in ([0, 1, 0], [0, 0, -1], [0, -0.7, 0.7]):
        rows.append(("Synapses on Soma", r * np.asarray(d) / np.linalg.norm(d)))
    for x in (8.0, 14.0, 20.0):
        rows.append(("Synapses Dendrite 1", np.array([x, 0.0, -(neuron.dendrite_radius + OFF)])))
    for x in (-8.0, -18.0):
        rows.append(("Synapses Dendrite 2", np.array([x, 0.0, neuron.dendrite_radius + OFF])))
    for k, s in enumerate(neuron.spines):
        top = s.base + s.axis * (s.neck_length + s.head_radius * 0.8 + s.head_radius + OFF)
        rows.append((f"TS {k + 1} Synapses (V)", top))
    return rows


def _points(neuron, extra=()):
    rows = _rows(neuron) + list(extra)
    names = [n for n, _ in rows]
    return PT.AnnotatedPoints(np.array([p for _, p in rows]), names, [PT.normalize_section(n) for n in names])


def _write_csv(path, rows, z_scale=1.0):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["object", "object_name", "contour", "point", "x_px", "y_px", "z_slice"])
        for k, (name, p) in enumerate(rows):
            w.writerow([k, name, 1, 1, p[0], p[1], p[2] / z_scale])


def test_section_names():
    n = PT.normalize_section
    assert n("Synapses on Soma") == "soma"
    assert n("Synapses Dendrite 5") == "dendrite 5"
    assert n("TS 68 Synapses (c) - YES") == "spine TS68"
    assert n("Synapses TS1 (Yes-agree)") == "spine TS1"
    assert n("Synapses onto TS2") == "spine TS2"
    with pytest.raises(PT.PointsError):
        n("Mystery object")


def test_read_points_scales_z(tmp_path):
    path = tmp_path / "p.csv"
    _write_csv(path, [("Synapses on Soma", np.array([1.0, 2.0, 30.0]))], z_scale=10.0)
    pts = PT.read_points(path, z_scale=10.0)
    assert np.allclose(pts.xyz, [[1.0, 2.0, 30.0]])
    assert pts.sections == ["soma"]


def test_snap_is_exact(synthetic):
    m = synthetic.mesh
    rng = np.random.default_rng(1)
    xyz = m.vertices[rng.choice(len(m.vertices), 20)] + rng.normal(scale=0.3, size=(20, 3))
    snap = PT.snap_points(m.vertices, m.faces, xyz)
    # brute force over every face
    for i, p in enumerate(xyz):
        F = np.asarray(m.faces)
        q = PT._closest_on_triangles(np.repeat(p[None], len(F), 0), m.vertices[F[:, 0]], m.vertices[F[:, 1]],
                                     m.vertices[F[:, 2]])
        assert np.isclose(snap.distance[i], np.linalg.norm(q - p, axis=1).min())


def test_random_walker_reproduces_two_seeds():
    # a path of four faces 0-1-2-3, seeds at both ends: the middle splits by conductance
    fa, fb = np.array([0, 1, 2]), np.array([1, 2, 3])
    P = PT.random_walker(4, fa, fb, np.array([1.0, 1e-3, 1.0]), np.array([0, 3]), np.array([0, 1]), 2)
    assert P.argmax(1).tolist() == [0, 0, 1, 1]
    assert np.allclose(P.sum(1), 1.0)


@pytest.fixture(scope="module")
def guided(synthetic, synthetic_sdf):
    pts = _points(synthetic, extra=[("Synapses on Soma", np.array([0.0, 60.0, 0.0]))])  # an outlier
    return partition_mesh(synthetic.mesh, cut_mode="plane", sdf=synthetic_sdf, points=pts, **SMALL), pts


def test_guided_partition_agrees_with_every_point(guided):
    result, pts = guided
    assert result.checks.ok, result.checks.failures
    assert result.checks.points_agree
    recs = result.point_records
    assert len(recs) == len(pts)
    used = [r for r in recs if r["used"]]
    assert all(r["agrees"] for r in used)
    assert sum(not r["used"] for r in recs) == 1  # the outlier
    by_section = {p.section: p for p in result.parts if p.section}
    assert by_section["soma"].label == "soma" and by_section["soma"].id == 0
    assert by_section["dendrite 1"].label == "dendrite"
    assert by_section["dendrite 2"].label == "dendrite"
    spines = [s for s in by_section if s.startswith("spine")]
    assert len(spines) == 3 and all(by_section[s].label == "spine" for s in spines)


def test_guided_spine_part_is_the_spine(guided, synthetic):
    """The spread labels stop at the neck: each spine part holds its head and is small."""
    result, _ = guided
    total = sum(p.area for p in result.parts)
    for k, s in enumerate(synthetic.spines):
        part = next(p for p in result.parts if p.section == f"spine TS{k + 1}")
        head = s.base + s.axis * (s.neck_length + s.head_radius * 0.8)
        v = part.mesh.vertices
        assert np.linalg.norm(v - head, axis=1).min() < s.head_radius
        assert part.area < 0.05 * total


def test_guided_saves_points_json(guided, tmp_path):
    result, _ = guided
    out = result.save(tmp_path / "out")
    recs = json.loads((out / "points.json").read_text())["points"]
    assert {"row", "section", "distance", "part", "agrees", "used", "unresolved"} <= set(recs[0])
    parts = json.loads((out / "parts.json").read_text())["parts"]
    assert parts[0]["section"] == "soma"
    assert check_output_dir(out).ok


def test_annotated_spines_may_touch(guided):
    """spines_separate exempts a junction between two spines that both carry a section."""
    result, _ = guided
    recs = [j.to_record() for j in result.junctions]
    j = next(r for r in recs if result.parts[r["parts"][1]].label == "spine")
    labels = ["spine"] * len(result.parts)  # pretend the parent is a spine too
    meshes = [(p.mesh.vertices, p.mesh.faces) for p in result.parts]
    caps = [p.caps for p in result.parts]
    plain = check_partition(meshes, caps, [j], result.input_volume, labels=labels)
    assert not plain.spines_separate
    sections = [p.section or f"x{p.id}" for p in result.parts]
    assert check_partition(meshes, caps, [j], result.input_volume, labels=labels, sections=sections).spines_separate


def test_conflicting_point_is_unresolved(synthetic, synthetic_sdf):
    """Two sections' points on one triangle cannot both agree: the smaller section's is reported."""
    pts = _points(synthetic)
    i = next(k for k, s in enumerate(pts.sections) if s == "spine TS1")
    twin = pts.xyz[i] + np.array([0.0, 0.0, 1e-3])
    pts2 = PT.AnnotatedPoints(np.vstack([pts.xyz, twin]), pts.names + ["TS 9 Synapses"],
                              pts.sections + ["spine TS9"])
    result = partition_mesh(synthetic.mesh, cut_mode="edge", sdf=synthetic_sdf, points=pts2, **SMALL)
    rec = result.point_records[-1]
    assert rec["unresolved"] and "nearest mesh triangle" in rec["unresolved"]
    assert result.checks.points_agree  # unresolved points are warnings, not failures
    assert any("unresolved" in w for w in result.checks.warnings)


def test_cli_points(synthetic, synthetic_sdf, tmp_path):
    mesh_path = tmp_path / "neuron.obj"
    synthetic.mesh.export(mesh_path)
    sdf_path = tmp_path / "neuron.sdf"
    write_sdf(sdf_path, synthetic_sdf)
    csv_path = tmp_path / "points.csv"
    _write_csv(csv_path, _rows(synthetic), z_scale=2.0)
    out = tmp_path / "out"
    code = main(["--input", str(mesh_path), "--output-dir", str(out), "--sdf-file", str(sdf_path), "--quiet",
                 "--points", str(csv_path), "--points-z-scale", "2", "--points-max-distance", "1"])
    assert code == 0
    recs = json.loads((out / "points.json").read_text())["points"]
    assert all(r["agrees"] for r in recs)
    assert "points_used" in (out / "partition_log.txt").read_text()


def test_cli_points_bad_file(synthetic, tmp_path, capsys):
    mesh_path = tmp_path / "neuron.obj"
    synthetic.mesh.export(mesh_path)
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n")
    code = main(["--input", str(mesh_path), "--output-dir", str(tmp_path / "o"), "--quiet", "--points", str(bad)])
    assert code == 2
    assert "cannot read points" in capsys.readouterr().err


def test_holdout_accuracy(synthetic, synthetic_sdf):
    from neuromesh.partition.topology import twin_halfedges

    v, f = np.asarray(synthetic.mesh.vertices), np.asarray(synthetic.mesh.faces)
    pts = _points(synthetic)
    acc, conf = PT.holdout_accuracy(v, f, twin_halfedges(f, len(v)), synthetic_sdf, pts, folds=2, tie_distance=0.2)
    assert 0.0 <= acc <= 1.0
    assert all(a != b for a, b in conf)


def _one_marked_spine(neuron):
    """Points on the soma, both dendrites and spine 1 only: spines 2 and 3 hold no point."""
    rows = [r for r in _rows(neuron) if not r[0].startswith(("TS 2 ", "TS 3 "))]
    rows.append(("TS 2 Synapses (V)", np.array([0.0, 60.0, 0.0])))  # an outlier: ignored, spine 2 stays unmarked
    names = [n for n, _ in rows]
    return PT.AnnotatedPoints(np.array([p for _, p in rows]), names, [PT.normalize_section(n) for n in names])


def test_fold_unmarked_spines(synthetic, synthetic_sdf, tmp_path):
    pts = _one_marked_spine(synthetic)
    kw = dict(cut_mode="plane", sdf=synthetic_sdf, points=pts, **SMALL)
    off = partition_mesh(synthetic.mesh, **kw)
    on = partition_mesh(synthetic.mesh, fold_unmarked_spines=True, **kw)
    spines = lambda r: [p for p in r.parts if p.label == "spine"]
    # without the option both point-less spines stay parts of their own
    assert len(spines(off)) == 3
    assert sorted(str(p.section) for p in spines(off)) == ["None", "None", "spine TS1"]
    # with it they join their dendrite; the marked spine stays
    assert [p.section for p in spines(on)] == ["spine TS1"]
    assert len(on.parts) == len(off.parts) - 2
    assert on.checks.ok, on.checks.failures
    assert on.tunnels_folded == []
    assert on.log["fold_unmarked_spines"] == dict(folded=2, into_soma=0, into_dendrite=2, into_spine=0, kept=0,
                                                  with_tunnel=0)
    folds = [c for c in on.log["spine_merges"] if c["kind"] == "unmarked_spine_folded"]
    assert len(folds) == 2 and all(on.parts[c["part"]].label == "dendrite" for c in folds)
    assert set(on.face_parts.tolist()) == set(range(len(on.parts)))
    out = on.save(tmp_path / "on")
    recs = json.loads((out / "parts.json").read_text())["parts"]
    assert sum(r["folded_spines"]["count"] for r in recs) == 2
    assert "fold-unmarked-spines: 2 spines folded" in (out / "partition_log.txt").read_text()
    # off: no trace of the option in the outputs (as before it existed)
    out = off.save(tmp_path / "off")
    assert "folded_spines" not in (out / "parts.json").read_text()
    assert "fold_unmarked_spines" not in (out / "partition_log.txt").read_text()


def test_fold_unmarked_spines_needs_points(synthetic, synthetic_sdf, tmp_path):
    with pytest.raises(ValueError, match="needs points"):
        partition_mesh(synthetic.mesh, sdf=synthetic_sdf, fold_unmarked_spines=True)
    path = tmp_path / "in.obj"
    synthetic.mesh.export(path)
    assert main(["--input", str(path), "--output-dir", str(tmp_path / "o"), "--fold-unmarked-spines",
                 "--quiet"]) == 2


# -- fold_unmarked_spines on hand-made parts: spine 1 of the synthetic neuron cut into neck and head


def _neck_head_regularizer(neuron, seed_neck: bool):
    """A guided regularizer on: soma 0, +x dendrite 1, -x dendrite 2, spine 1's neck 3 and head 4.
    Soma faces are seeded (section 0, soma); with ``seed_neck`` the neck is a marked spine (section 1)."""
    from neuromesh.partition import merge as M
    from neuromesh.partition.topology import twin_halfedges

    m = neuron.mesh
    V, F = np.asarray(m.vertices), np.asarray(m.faces)
    c = V[F].mean(1)
    s = neuron.spines[0]
    t = (c - s.base) @ s.axis
    radial = np.linalg.norm((c - s.base) - np.outer(t, s.axis), axis=1)
    on_spine = (t > -0.05) & (radial < s.head_radius * 1.6)
    labels = np.where(c[:, 0] > neuron.soma_radius + 0.5, 1, np.where(c[:, 0] < -neuron.soma_radius - 0.5, 2, 0))
    labels[on_spine & (t < s.neck_length * 0.7)] = 3
    labels[on_spine & (t >= s.neck_length * 0.7)] = 4
    seed = np.full(len(F), -1)
    seed[labels == 0] = 0
    if seed_neck:
        seed[labels == 3] = 1
    areas = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    r = M._Regularizer(F, twin_halfedges(F, len(V)), labels, 0, 1, M.RegularizeReport(), sdf=np.ones(len(F)),
                       face_areas=areas, rule=M.KindRule(), vertices=V, seed_section=seed,
                       section_kinds=["soma", "spine"], fold_unmarked_spines=True)
    kinds = ["soma", "dendrite", "dendrite", "spine", "spine"]
    return r, kinds, labels


def test_fold_unmarked_chain(synthetic):
    """A point-less head on a point-less neck on a dendrite: the neck folds first, the head
    waits a pass and then follows it, so both end up in the dendrite."""
    r, kinds, labels = _neck_head_regularizer(synthetic, seed_neck=False)
    assert r.merge_unmarked_spines(r.loops_by_part(), kinds)
    assert (r.labels[labels == 3] == 1).all() and (r.labels[labels == 4] == 4).all()  # the head waited
    assert r.merge_unmarked_spines(r.loops_by_part(), kinds)
    assert (r.labels[labels == 4] == 1).all()
    assert [c["kind"] for c in r.report.cases] == ["unmarked_spine_folded"] * 2
    assert r.unmarked_spine_faces[(labels == 3) | (labels == 4)].all()


def test_fold_unmarked_into_marked_spine(synthetic):
    """A point-less head on a marked neck joins that spine, which keeps its section."""
    r, kinds, labels = _neck_head_regularizer(synthetic, seed_neck=True)
    assert r.merge_unmarked_spines(r.loops_by_part(), kinds)
    assert (r.labels[labels == 4] == 3).all()
    assert r.part_sections()[3] == 1
    assert [c["kind"] for c in r.report.cases] == ["unmarked_spine_folded_into_spine"]
    assert not r.unmarked_spine_faces.any()  # nothing moved into a soma or dendrite
    assert not r.merge_unmarked_spines(r.loops_by_part(), kinds)  # the marked spine itself stays


def test_fold_unmarked_kept_when_only_spines_to_lean_on(synthetic):
    """Point-less spines with nothing to join (every neighbour a point-less spine; here every
    part is called one) are merged pairwise and kept, with the reason, and not folded later."""
    r, kinds, labels = _neck_head_regularizer(synthetic, seed_neck=False)
    r.seed_section[:] = -1
    r.locked[:] = False
    kinds = ["spine"] * 5
    assert r.merge_unmarked_spines(r.loops_by_part(), kinds)
    kept = [c for c in r.report.cases if c["kind"] == "unmarked_spine_kept"]
    assert kept and all("no soma, dendrite or marked-spine parent" in c["reason"] for c in kept)
    assert not any(c["kind"].startswith("unmarked_spine_folded") for c in r.report.cases)
    assert not r.unmarked_spine_faces.any()
    n = len(np.unique(r.labels))
    assert n < 5 and r.kept_unmarked.any()


def test_fold_unmarked_spine_with_tunnel():
    """A point-less handle spine (two necks: a tunnel) is folded anyway: the tunnel is
    reported as intentional for its dendrite, and no_tunnel_moved stays True."""
    pytest.importorskip("manifold3d")
    from neuromesh.partition.sdf import compute_sdf
    from neuromesh.partition.synthetic import make_synthetic_neuron

    syn = make_synthetic_neuron(spine_positions=((+1, 11.0, 0.0),), handle_spines=((+1, 16.0, 90.0),))
    rows = [r for r in _rows(syn) if not r[0].startswith("TS 2 ")]
    names = [n for n, _ in rows]
    pts = PT.AnnotatedPoints(np.array([p for _, p in rows]), names, [PT.normalize_section(n) for n in names])
    r = partition_mesh(syn.mesh, cut_mode="edge", sdf=compute_sdf(syn.mesh).values, points=pts,
                       fold_unmarked_spines=True, **SMALL)
    assert r.checks.ok, r.checks.failures
    assert r.checks.no_tunnel_moved
    assert [p.section for p in r.parts if p.label == "spine"] == ["spine TS1"]
    case = next(c for c in r.log["spine_merges"] if c["kind"] == "unmarked_spine_folded_with_tunnel")
    parent = r.parts[case["part"]]
    assert parent.label == "dendrite"
    assert r.tunnels_folded and f"part {parent.id} (dendrite)" in r.tunnels_folded[0]
    assert r.tunnels_folded[0] in r.checks.warnings
    assert r.log["fold_unmarked_spines"]["with_tunnel"] == 1
