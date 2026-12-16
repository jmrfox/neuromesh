"""D-29: a tunnel in a soma/dendrite part goes to the spine next to it when it is that spine's base
(a thin patch close to the junction); artifact holes stay where they are."""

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


def _sdf(syn, thick_base: bool = False):
    """Thickness: necks, bar and heads thin, dendrites thick, soma thicker.  ``thick_base``: the
    toric spine's necks and bar below ``CUT`` read as thick as the dendrite."""
    c = syn.mesh.triangles_center
    out = np.full(len(c), 2.0)
    for s in syn.spines:
        t = (c - s.base) @ s.axis
        near = (np.abs(c[:, 0] - s.base[0]) < 2.0) & (np.linalg.norm(c[:, 1:], axis=1) > 1.02 * syn.dendrite_radius)
        thin = near & (t > -0.05)
        if thick_base and s.second_base is not None:
            thin &= t > CUT
        out[thin] = 0.4
    out[np.linalg.norm(c, axis=1) < 1.02 * syn.soma_radius] = 8.0
    return out


def _fix(syn, seg, sdf):
    from neuromesh.partition.spine_base import fix_spine_bases

    m = syn.mesh
    f = np.asarray(m.faces, dtype=np.int64)
    v = np.asarray(m.vertices)
    twin = twin_halfedges(f, len(v))
    tree = build_part_graph(v, f, twin, seg, 0, sdf, m.area_faces, rule=KindRule(), min_faces=10)
    return tree, fix_spine_bases(v, f, twin, sdf, tree)


def test_fast_genus_matches_patch_genus(toric):
    from neuromesh.partition.spine_base import _Patch

    f = np.asarray(toric.mesh.faces)
    c = toric.mesh.triangles_center
    geo = _Patch(f)
    for keep in (np.ones(len(f), bool), c[:, 0] > 10.9, c[:, 0] < 11.5, (c[:, 1] < 1.2) & (c[:, 0] > 0),
                 (c[:, 1] > 1.4) | (c[:, 0] < 11.0)):
        sub = f[keep]
        comp = label_components(twin_halfedges(f, len(toric.mesh.vertices)), np.where(keep, 0, 1))[1]
        pieces = len(np.unique(comp[keep]))
        assert geo.count(keep) == (patch_genus(sub), pieces)


@pytest.mark.parametrize("mode", ["edge", "plane"])
def test_spine_base_left_in_the_dendrite_goes_to_its_spine(toric, mode, tmp_path):
    """A toric spine cut above its ring-shaped base: the ring (a tunnel) is in the dendrite.  The
    fix hands the base to the spine; with the switch off the tunnel stays in the dendrite."""
    from neuromesh.partition.pipeline import partition_mesh

    seg, sdf = _segments(toric), _sdf(toric)
    r = partition_mesh(toric.mesh, mode, sdf=sdf, segments=seg, min_faces=10)
    assert r.checks.ok, r.checks.failures
    assert r.log["tunnels_in_non_spine"] == 0
    for p in r.parts:
        if p.label != "spine":
            assert patch_genus(p.mesh.faces[: p.surface_faces]) == 0
    took = [p for p in r.parts if p.spine_base_from]
    assert len(took) == 1 and took[0].label == "spine"
    rec = took[0].spine_base_from[0]
    assert rec["tunnels"] == 1 and rec["thickness_scores"][0] < 0.5 and rec["reach_junction_radii"][0] <= 4
    assert r.log["spine_base_fix"].startswith("moved 1 of 1")
    assert len(r.spine_base_lines) == 1 and "moved into spine part" in r.spine_base_lines[0]
    r.save(tmp_path)
    parts = json.loads((tmp_path / "parts.json").read_text())["parts"]
    assert [p["id"] for p in parts if "spine_base_from" in p] == [took[0].id]
    assert "  tunnel in part" in (tmp_path / "partition_log.txt").read_text()

    off = partition_mesh(toric.mesh, mode, sdf=sdf, segments=seg, min_faces=10, spine_base_fix=False)
    assert off.checks.ok
    assert off.log["tunnels_in_non_spine"] == 1
    assert "spine_base_fix" not in off.log and not any(p.spine_base_from for p in off.parts)
    # the rebuild keeps the part ids: only the moved patch changes part
    assert [p.label for p in off.parts] == [p.label for p in r.parts]
    assert (off.face_parts == r.face_parts).mean() > 0.99
    assert {int(x) for x in r.face_parts[off.face_parts != r.face_parts]} == {took[0].id}


def test_thick_patch_is_left(toric):
    """Same shape, but the ring reads as thick as the dendrite: an artifact, not a spine base."""
    tree, res = _fix(toric, _segments(toric), _sdf(toric, thick_base=True))
    assert list(res.tunnels.values()) == [1]
    assert res.moves == []
    assert any("too thick" in a.reason for a in res.attempts)
    assert np.array_equal(res.labels, tree.labels)


def test_artifact_handle_far_from_a_joint_is_left(toric):
    """A handle in a thick dendrite with no spine junction near it (the toric spine left entirely in
    the dendrite; the dendrite's own spine is 6 units away, its junction radius about 0.2)."""
    tree, res = _fix(toric, _segments(toric, toric_part=False), _sdf(toric))
    assert sum(res.tunnels.values()) == 2  # the ring and the handle through the head
    assert res.moves == []
    assert res.attempts == []  # no spine's patch within reach removes either
    assert all("no spine's patch within 4" in a.reason for rs in res.reasons.values() for a in rs)
    assert np.array_equal(res.labels, tree.labels)


def test_cli_switch():
    assert build_parser().parse_args(["--input", "a", "--output-dir", "b"]).spine_base_fix is True
    assert build_parser().parse_args(["--input", "a", "--output-dir", "b", "--no-spine-base-fix"]).spine_base_fix is False


def test_parent_about_as_thin_as_the_spine_is_left(toric):
    """F-1: the score's scale is too short when the parent is barely thicker than the spine."""
    sdf = _sdf(toric)
    sdf[sdf == 2.0] = 0.6  # the dendrites: 1.5 times the spine's 0.4
    tree, res = _fix(toric, _segments(toric), sdf)
    assert res.moves == []
    assert [a.reason for rs in res.reasons.values() for a in rs][0].startswith("{spine} and the parent are too alike")


def test_part_with_a_tunnel_and_no_spine_is_counted():
    """F-3: a tunnel in a part with no spine attached is counted and gets its reason."""
    pytest.importorskip("manifold3d")
    from neuromesh.partition.synthetic import make_synthetic_neuron

    syn = make_synthetic_neuron(spine_positions=((-1, 14.0, 200.0),), handle_spines=((+1, 11.0, 0.0),))
    tree, res = _fix(syn, _segments(syn, toric_part=False), _sdf(syn))
    plus = int(tree.labels[np.argmax(syn.mesh.triangles_center[:, 0])])  # the +x dendrite: no spine on it
    assert res.tunnels.get(plus) == 1
    assert [a.reason for a in res.reasons[plus]] == ["no spine attached to this part"]


def test_two_rings_are_taken_one_at_a_time_and_nothing_else_moves():
    """F-2 and F-8: two bars make two rings at the base; each is judged and logged on its own, and
    every face outside the moved patch keeps its part."""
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
    report = PL._SpineBaseReport()
    log = {}
    new = PL._fix_spine_bases(v, f, twin, sdf, m.area_faces, tree, None, PartitionOptions(min_faces=10), log, report)
    assert log["spine_base_fix"].startswith("moved 2 of 2"), log
    moved = [e for e in report.entries if "score" in e]
    assert len(moved) == 2 and len(report.entries) == 2  # one line per tunnel
    rec = [r for rs in report.records.values() for r in rs]
    assert len(rec) == 1 and rec[0]["tunnels"] == 2 and len(rec[0]["thickness_scores"]) == 2
    changed = new.labels != tree.labels
    assert changed.any() and set(new.labels[changed].tolist()) == {moved[0]["spine"]}
    assert set(tree.labels[changed].tolist()) == {moved[0]["part"]}
