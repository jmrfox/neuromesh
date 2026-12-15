"""The interactive viewer (D-24): neuromesh.viz builds one HTML page from a results folder."""

import json

import numpy as np
import pytest
import trimesh

from neuromesh.partition import partition_mesh
from neuromesh.partition.merge import patch_genus

from .test_points import SMALL, _points

pytest.importorskip("plotly")
from neuromesh import viz  # noqa: E402


def _config(html: str) -> dict:
    start = html.index("const CFG = ") + len("const CFG = ")
    return json.loads(html[start: html.index(";\n", start)])


def _layers(html: str) -> list[str]:
    """Names of the figure's traces after the part meshes."""
    start = html.index("const FIG = ") + len("const FIG = ")
    fig = json.loads(html[start: html.index(";\n", start)])
    return [t.get("name", "") for t in fig["data"][_config(html)["nMesh"]:]]


def _meta(html: str) -> list[dict]:
    start = html.index("const META = ") + len("const META = ")
    return json.loads(html[start: html.index(";\n", start)])


def test_saved_face_sdf_matches_parts(synthetic_partition):
    result, out = synthetic_partition
    surface = np.load(out / "face_sdf.npz")["surface"]
    assert len(surface) == sum(p.surface_faces for p in result.parts)
    first = result.parts[0]
    assert np.allclose(surface[: first.surface_faces], first.face_sdf)


def test_viewer_from_synthetic_run(synthetic_partition, tmp_path):
    result, out = synthetic_partition
    page = viz.build_viewer(out, tmp_path / "v.html", title="synthetic <neuron>")
    html = page.read_text(encoding="utf-8")
    cfg, meta = _config(html), _meta(html)
    assert cfg["nMesh"] == len(result.parts)
    assert [m["orig"] for m in meta] == [p.label for p in result.parts]
    assert all(f'"name":"part {p.id}"' in html for p in result.parts)
    assert cfg["sdf"] is not None and cfg["sdf"]["spineCut"] is not None  # thresholds read from the log
    assert all(m["faceLog"] and len(m["hist"]) == viz.HIST_BINS for m in meta)
    layers = _layers(html)
    assert cfg["points"] == 0 and not any(n.startswith("Points: ") for n in layers)  # no points.json
    assert cfg["holes"] is None and not any(n.startswith("Holes") for n in layers)  # not asked
    assert "Junctions: attachments" in layers
    assert "synthetic &lt;neuron&gt;" in html  # the title is escaped


def test_viewer_points_layer(synthetic, synthetic_sdf, tmp_path):
    pts = _points(synthetic, extra=[("Synapses on Soma", np.array([0.0, 60.0, 0.0]))])  # an outlier
    result = partition_mesh(synthetic.mesh, cut_mode="plane", sdf=synthetic_sdf, points=pts, **SMALL)
    out = result.save(tmp_path / "run")
    recs = json.loads((out / "points.json").read_text())["points"]
    assert np.allclose([r["position"] for r in recs], pts.xyz, atol=1e-3)
    html = viz.build_viewer(out, tmp_path / "v.html").read_text(encoding="utf-8")
    cfg, meta = _config(html), _meta(html)
    assert cfg["points"] == len(pts)
    layers = _layers(html)
    assert "Points: on their own section" in layers
    assert any(n.startswith("Points: not used") for n in layers)  # the outlier
    assert "Section names" in layers and '"TS1"' in html
    assert meta[0]["section"] == "soma" and meta[0]["points"]["agree"] >= 3
    no_pts = viz.build_viewer(out, tmp_path / "n.html", points=False).read_text(encoding="utf-8")
    assert not any(n.startswith("Points: ") for n in _layers(no_pts))


def _torus_run(tmp_path):
    """A results folder by hand: a sphere soma and a torus 'dendrite' (genus 1), no SDF file."""
    run = tmp_path / "torus_run"
    (run / "parts").mkdir(parents=True)
    soma = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    ring = trimesh.creation.torus(major_radius=3.0, minor_radius=0.6, major_sections=48, minor_sections=16)
    ring.apply_translation([6.0, 0.0, 0.0])
    records = []
    for i, (label, m) in enumerate((("soma", soma), ("dendrite", ring))):
        name = f"parts/part_{i:03d}_{label}.obj"
        m.export(run / name)
        records.append({"id": i, "label": label, "faces": len(m.faces), "volume": float(m.volume),
                        "area": float(m.area), "mean_sdf": 0.5, "section": None, "file": name, "caps": []})
    (run / "parts.json").write_text(json.dumps({"input_volume": 1.0, "parts": records}))
    return run, ring


def test_locate_tunnels_finds_the_handle(tmp_path):
    _, ring = _torus_run(tmp_path)
    assert patch_genus(ring.faces) == 1
    spots = viz.locate_tunnels(ring.vertices, ring.faces)
    assert len(spots) == 1
    centre, radius = spots[0]
    assert np.linalg.norm(centre - ring.vertices.mean(axis=0)) < 3.0 + 0.6 + 1e-6  # on the ring
    assert radius < 2 * (3.0 + 0.6)  # a crop, not the whole part
    sphere = trimesh.creation.icosphere(subdivisions=3)
    assert viz.locate_tunnels(sphere.vertices, sphere.faces) == []


def test_viewer_hole_layer_and_no_sdf(tmp_path):
    run, _ = _torus_run(tmp_path)
    spots = viz.tunnel_spots(run)
    assert [(s["name"], s["part"], s["label"]) for s in spots] == [("T1", 1, "dendrite")]
    html = viz.build_viewer(run, holes=True).read_text(encoding="utf-8")  # default: <run>/viewer.html
    cfg = _config(html)
    assert cfg["holes"] == 1 and "Holes (tunnels) in soma/dendrites" in _layers(html) and '"T1"' in html
    assert cfg["sdf"] is None  # no face_sdf.npz: thickness colours and histogram are left out
    assert (run / "viewer.html").exists()


def test_cli(synthetic_partition, tmp_path, capsys):
    _, out = synthetic_partition
    assert viz.main([str(out), "-o", str(tmp_path / "cli.html")]) == 0
    assert (tmp_path / "cli.html").stat().st_size > 1_000_000  # plotly.js is inlined
    assert viz.main([str(tmp_path / "nowhere")]) == 2
    assert "no parts.json" in capsys.readouterr().err
