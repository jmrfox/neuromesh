"""D-34: every tunnel in a soma/dendrite part goes into a spine: the spine its patch touches, or a new
spine part ("spine H<n>"); a patch holding another section's points is not taken."""

import json

import numpy as np
import pytest

from neuromesh.partition.cli import build_parser
from neuromesh.partition.merge import KindRule, build_part_graph, patch_genus
from neuromesh.partition.topology import label_components, twin_halfedges

BRIDGE = 0.15  # height of the thin bar (radius 0.08) joining the toric spine's two necks, above the dendrite
CUT = 0.35  # the spine part starts this high on its necks: above the bar, so the ring stays in the dendrite


@pytest.fixture(scope="module")
def toric():
    """Neuron with a toric spine (two necks to one head, joined by a bar near the dendrite) on +x,
    a plain spine further along +x and one on -x."""
    pytest.importorskip("manifold3d")
    from neuromesh.partition.synthetic import make_synthetic_neuron

    return make_synthetic_neuron(spine_positions=((+1, 17.0, 90.0), (-1, 14.0, 200.0)),
                                 handle_spines=((+1, 11.0, 0.0),), handle_bridge=BRIDGE,
                                 handle_bridge_radius=0.08)


def _segments(syn, toric_part: bool = True):
    """Hand segmentation: soma, the two dendrites, each spine above its base; the toric spine only
    above ``CUT`` (its ring-shaped base stays in the dendrite), or not at all."""
    c = syn.mesh.triangles_center
    seg = np.zeros(len(c), dtype=np.int64)
    seg[c[:, 0] > 0.95 * syn.soma_radius] = 1
    seg[c[:, 0] < -0.95 * syn.soma_radius] = 2
    nxt = 3
    for s in syn.spines:
        t = (c - s.base) @ s.axis
        if s.second_base is None:
            radial = np.linalg.norm((c - s.base) - np.outer(t, s.axis), axis=1)
            seg[(t > 0.05) & (radial < 1.6 * s.head_radius)] = nxt
        elif toric_part:
            seg[(t > CUT) & (np.abs(c[:, 0] - 11.6) < 1.5)] = nxt
        else:
            continue
        nxt += 1
    return seg


def _sdf(syn):
    """Thickness: necks, bar and heads thin, dendrites thick, soma thicker."""
    c = syn.mesh.triangles_center
    out = np.full(len(c), 2.0)
    for s in syn.spines:
        near = (np.abs(c[:, 0] - s.base[0]) < 2.0) & (np.linalg.norm(c[:, 1:], axis=1) > 1.02 * syn.dendrite_radius)
        out[near & ((c - s.base) @ s.axis > -0.05)] = 0.4
    out[np.linalg.norm(c, axis=1) < 1.02 * syn.soma_radius] = 8.0
    return out


def _move(syn, seg, seed_section=None):
    from neuromesh.partition.tunnels import move_tunnels

    m = syn.mesh
    f = np.asarray(m.faces, dtype=np.int64)
    v = np.asarray(m.vertices)
    twin = twin_halfedges(f, len(v))
    tree = build_part_graph(v, f, twin, seg, 0, _sdf(syn), m.area_faces, rule=KindRule(), min_faces=10)
    return tree, move_tunnels(v, f, twin, tree, seed_section=seed_section)


def test_fast_genus_matches_patch_genus(toric):
    from neuromesh.partition.tunnels import _Patch

    f = np.asarray(toric.mesh.faces)
    c = toric.mesh.triangles_center
    geo = _Patch(f)
    for keep in (np.ones(len(f), bool), c[:, 0] > 10.9, c[:, 0] < 11.5, (c[:, 1] < 1.2) & (c[:, 0] > 0),
                 (c[:, 1] > 1.4) | (c[:, 0] < 11.0)):
        sub = f[keep]
        comp = label_components(twin_halfedges(f, len(toric.mesh.vertices)), np.where(keep, 0, 1))[1]
        pieces = len(np.unique(comp[keep]))
        assert geo.count(keep) == (patch_genus(sub), pieces)


def _no_tunnels_outside_spines(r):
    assert r.log["tunnels_in_non_spine"] == 0
    for p in r.parts:
        if p.label != "spine":
            assert patch_genus(p.mesh.faces[: p.surface_faces]) == 0


@pytest.mark.parametrize("mode", ["edge", "plane"])
def test_ring_base_left_in_the_dendrite_joins_its_spine(toric, mode, tmp_path):
    """A toric spine cut above its ring-shaped base: the ring (a tunnel) is in the dendrite.  The patch
    around it touches the spine, so it joins that spine; with the switch off the tunnel stays."""
    from neuromesh.partition.pipeline import partition_mesh

    seg, sdf = _segments(toric), _sdf(toric)
    r = partition_mesh(toric.mesh, mode, sdf=sdf, segments=seg, min_faces=10)
    assert r.checks.ok, r.checks.failures
    _no_tunnels_outside_spines(r)
    took = [p for p in r.parts if p.tunnels_from]
    assert len(took) == 1 and took[0].label == "spine" and not (took[0].section or "").startswith("spine H")
    assert r.log["tunnels_to_spines"] == "moved 1 of 1 tunnel(s) in soma/dendrite parts into spines (0 new spine part(s))"
    assert len(r.tunnel_lines) == 1 and f"into spine part {took[0].id}" in r.tunnel_lines[0]
    r.save(tmp_path)
    parts = json.loads((tmp_path / "parts.json").read_text())["parts"]
    assert [p["id"] for p in parts if "tunnels_from" in p] == [took[0].id]
    assert "  tunnel in part" in (tmp_path / "partition_log.txt").read_text()

    off = partition_mesh(toric.mesh, mode, sdf=sdf, segments=seg, min_faces=10, tunnels_to_spines=False)
    assert off.checks.ok
    assert off.log["tunnels_in_non_spine"] == 1
    assert "tunnels_to_spines" not in off.log and not any(p.tunnels_from for p in off.parts)
    # the part ids stay: only the moved patch changes part
    assert [p.label for p in off.parts] == [p.label for p in r.parts]
    assert (off.face_parts == r.face_parts).mean() > 0.99
    assert {int(x) for x in r.face_parts[off.face_parts != r.face_parts]} == {took[0].id}


def test_isolated_handle_becomes_its_own_spine(toric):
    """The toric spine left entirely in the dendrite (no spine part touches it): its two tunnels go
    into one new spine part, named "spine H1"; every other part keeps its faces."""
    from neuromesh.partition.pipeline import partition_mesh

    seg = _segments(toric, toric_part=False)
    r = partition_mesh(toric.mesh, "plane", sdf=_sdf(toric), segments=seg, min_faces=10)
    assert r.checks.ok, r.checks.failures
    _no_tunnels_outside_spines(r)
    new = [p for p in r.parts if p.section and p.section.startswith("spine H")]
    assert [(p.section, p.label) for p in new] == [("spine H1", "spine")]
    assert new[0].id == max(p.id for p in r.parts)  # numbered after the parts there were
    assert r.log["tunnels_to_spines"].startswith("moved 2 of 2")
    # the first tunnel makes the new spine; the second patch touches it, so it joins it
    assert len(r.tunnel_lines) == 2 and sum("into new spine part" in x for x in r.tunnel_lines) == 1
    assert all(x.endswith(f"spine part {new[0].id} (spine, spine H1)") for x in r.tunnel_lines)
    off = partition_mesh(toric.mesh, "plane", sdf=_sdf(toric), segments=seg, min_faces=10, tunnels_to_spines=False)
    assert len(off.parts) == len(r.parts) - 1
    moved = off.face_parts != r.face_parts
    assert set(r.face_parts[moved].tolist()) == {new[0].id}


def test_patch_holding_points_of_another_section_is_left(toric):
    """The same handle, with the dendrite's points on every face of the dendrite: any patch that removes
    a tunnel would carry them into a spine, so both tunnels stay, with the reason."""
    seg = _segments(toric, toric_part=False)
    tree0, _ = _move(toric, seg)
    plus = int(tree0.labels[np.argmax(toric.mesh.triangles_center[:, 0])])
    seed = np.where(tree0.labels == plus, 0, -1)
    tree, res = _move(toric, seg, seed_section=seed)
    assert res.moves == []
    assert res.left[plus] == ["every patch that removes it holds used points of another section"] * 2
    assert np.array_equal(res.labels, tree.labels)


def test_cli_switch():
    assert build_parser().parse_args(["--input", "a", "--output-dir", "b"]).tunnels_to_spines is True
    args = build_parser().parse_args(["--input", "a", "--output-dir", "b", "--no-tunnels-to-spines"])
    assert args.tunnels_to_spines is False


def test_two_rings_are_taken_one_at_a_time_and_nothing_else_moves():
    """Two bars make two rings at the base; each is moved and logged on its own, and every face
    outside the moved patches keeps its part."""
    pytest.importorskip("manifold3d")
    from neuromesh.partition import pipeline as PL
    from neuromesh.partition.pipeline import PartitionOptions
    from neuromesh.partition.synthetic import make_synthetic_neuron

    syn = make_synthetic_neuron(spine_positions=((+1, 17.0, 90.0), (-1, 14.0, 200.0)),
                                handle_spines=((+1, 11.0, 0.0),), handle_bridge=(0.1, 0.24),
                                handle_bridge_radius=0.04)
    m = syn.mesh
    f = np.asarray(m.faces, dtype=np.int64)
    v = np.asarray(m.vertices)
    twin = twin_halfedges(f, len(v))
    sdf = _sdf(syn)
    tree = build_part_graph(v, f, twin, _segments(syn), 0, sdf, m.area_faces, rule=KindRule(), min_faces=10)
    report = PL._TunnelReport()
    log = {}
    new = PL._fix_tunnels(v, f, twin, sdf, m.area_faces, tree, None, PartitionOptions(min_faces=10), log, report)
    assert log["tunnels_to_spines"].startswith("moved 2 of 2"), log
    assert len(report.entries) == 2 and all("target" in e for e in report.entries)  # one line per tunnel
    changed = new.labels != tree.labels
    targets = {e["target"] for e in report.entries}
    assert changed.any() and set(new.labels[changed].tolist()) <= targets
    assert set(tree.labels[changed].tolist()) == {report.entries[0]["part"]}


def test_neck_rule_is_off_in_the_tunnel_rebuild(toric, monkeypatch):
    """D-34's rebuild runs the part clean-up again with D-30 off: the labels already hold every neck
    move, and a new one there could only give the ring back or change faces away from the patch.  On
    the toric model the spine that takes the ring has that ring on the base side of its neck, so with
    the rule on the base would be looked at again."""
    from neuromesh.partition import merge as MG
    from neuromesh.partition import pipeline as PL
    from neuromesh.partition.pipeline import PartitionOptions

    m = toric.mesh
    f = np.asarray(m.faces, dtype=np.int64)
    v = np.asarray(m.vertices)
    twin = twin_halfedges(f, len(v))
    sdf = _sdf(toric)
    opts = PartitionOptions(min_faces=10)
    assert opts.spine_neck_ratio > 0
    tree = build_part_graph(v, f, twin, _segments(toric), 0, sdf, m.area_faces, rule=opts.kind_rule(), min_faces=10)
    ratios = []
    real = MG.build_part_graph

    def spy(*a, **kw):
        ratios.append(kw["rule"].spine_neck_ratio)
        return real(*a, **kw)

    monkeypatch.setattr(PL.M, "build_part_graph", spy)
    log = {}
    new = PL._fix_tunnels(v, f, twin, sdf, m.area_faces, tree, None, opts, log, PL._TunnelReport())
    assert log["tunnels_to_spines"].startswith("moved 1 of 1"), log
    assert ratios and all(r == 0 for r in ratios)
    assert not [c for c in new.report.cases if c["kind"].startswith("neck_")]
