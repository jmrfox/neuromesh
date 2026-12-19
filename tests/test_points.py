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


def test_spines_without_points_are_named(synthetic, synthetic_sdf, tmp_path):
    """D-28: with points, a spine holding no point that guided the partition stays a spine,
    named "spine NP<n>" (by part id), and every part says whether it holds a point; a section
    whose points were all too far is logged with its nearest part; without points nothing changes."""
    from neuromesh import viz

    rows = [r for r in _rows(synthetic) if not r[0].startswith(("TS 2 ", "TS 3 "))]
    top = synthetic.spines[1].base + synthetic.spines[1].axis * 57.0  # far above spine 2's head
    rows.append(("TS 2 Synapses (V)", top))  # an outlier: does not mark spine 2
    names = [n for n, _ in rows]
    pts = PT.AnnotatedPoints(np.array([p for _, p in rows]), names, [PT.normalize_section(n) for n in names])
    r = partition_mesh(synthetic.mesh, cut_mode="plane", sdf=synthetic_sdf, points=pts, **SMALL)
    rec = r.point_records[-1]
    assert not rec["used"]
    assert r.log["point_sections_all_too_far"] == [
        f"spine TS2: all 1 points too far from the surface; 1 nearest {rec['part_section']}"]
    assert rec["part_section"].startswith("spine NP")  # spine 2, which holds no point
    assert r.checks.ok, r.checks.failures
    spines = [p for p in r.parts if p.label == "spine"]
    assert len(spines) == 3
    np_spines = [p for p in spines if not p.has_points]
    assert [p.section for p in np_spines] == ["spine NP1", "spine NP2"]
    assert [p.id for p in np_spines] == sorted(p.id for p in np_spines)
    assert [p.section for p in spines if p.has_points] == ["spine TS1"]
    assert all(p.has_points for p in r.parts if p.label != "spine")
    assert r.log["point_spines_without_points"].startswith("2 of 3 spines")
    out = r.save(tmp_path / "run")
    recs = json.loads((out / "parts.json").read_text())["parts"]
    assert all(isinstance(rec["has_points"], bool) for rec in recs)
    assert check_output_dir(out).ok
    html = viz.build_viewer(out, tmp_path / "v.html").read_text(encoding="utf-8")
    start = html.index("const META = ") + len("const META = ")
    meta = json.loads(html[start: html.index(";\n", start)])
    assert sorted(m["section"] for m in meta if m.get("noPoints")) == ["spine NP1", "spine NP2"]
    # without points: no has_points, no NP names
    plain = partition_mesh(synthetic.mesh, cut_mode="plane", sdf=synthetic_sdf)
    assert all(p.has_points is None and p.section is None for p in plain.parts)
    assert "has_points" not in (plain.save(tmp_path / "plain") / "parts.json").read_text()


def test_neck_rule_runs_only_in_the_guided_pass(synthetic, synthetic_sdf, monkeypatch):
    """D-30 with points: the points-free shape pass leaves every spine whole, so only the guided pass
    decides (its cases are the ones logged), and D-34's rebuild runs with the rule off too."""
    from neuromesh.partition import merge as MG
    from neuromesh.partition import pipeline as PL

    ratios = []
    real = MG.build_part_graph

    def spy(*a, **kw):
        ratios.append(kw["rule"].spine_neck_ratio)
        return real(*a, **kw)

    monkeypatch.setattr(PL.M, "build_part_graph", spy)
    r = partition_mesh(synthetic.mesh, cut_mode="plane", sdf=synthetic_sdf, points=_points(synthetic), **SMALL)
    assert r.checks.ok, r.checks.failures
    assert ratios[0] == 0 and ratios[1] > 0  # shape pass off, guided pass on
    assert all(x == 0 for x in ratios[2:])  # D-34 rebuilds, if any
    assert r.log["neck_rule"].startswith("neck ring <=")
