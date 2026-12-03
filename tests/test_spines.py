"""Spine labels (D-15, D-16): spine chunks merge into one spine, spines only touch the soma or a
dendrite, and spines below a size threshold join the part they attach to."""

import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from .conftest import CGAL_OUTPUT

SESSION = Path("C:/Users/MainUser/.pane/sessions/__orchestration_session_1a52f6c0-899d-4776-87da-8e894bc68a41__")
# The person's part labels (a hint, D-17) and the partition run they label (its segment.seg).
# Override with $NEUROMESH_PART_LABELS and $NEUROMESH_LABELLED_RUN; the test skips without them.
LABELS = Path(os.environ.get("NEUROMESH_PART_LABELS", SESSION / "labels" / "part_labels_wrapped_v1.json"))
LABELLED_RUN = Path(os.environ.get("NEUROMESH_LABELLED_RUN", SESSION / "viz" / "wrapped_plane_sdf"))


def _footed(chunks: int):
    """A neuron with one spine on the soma (+z) standing on a wide foot, segmented by hand:
    soma, two dendrites, ``chunks`` foot pieces and the neck + head."""
    pytest.importorskip("manifold3d")
    from neuromesh.partition.synthetic import make_synthetic_neuron

    syn = make_synthetic_neuron(spine_positions=(), soma_spines=((0.0, 0.0, 0.8, 1.2),))
    spec = syn.spines[0]
    c = syn.mesh.triangles_center
    rho_x = np.linalg.norm(c[:, 1:], axis=1)
    seg = np.zeros(len(c), dtype=np.int64)  # soma
    seg[(c[:, 0] > 0.95 * syn.soma_radius) & (rho_x < 1.05 * syn.dendrite_radius)] = 1
    seg[(c[:, 0] < -0.95 * syn.soma_radius) & (rho_x < 1.05 * syn.dendrite_radius)] = 2
    t = c @ spec.axis - syn.soma_radius
    foot = (t > 0) & (t <= spec.foot_height)
    if chunks == 1:
        seg[foot] = 3
    else:
        seg[foot & (t <= spec.foot_height / 2)] = 3
        seg[foot & (t > spec.foot_height / 2)] = 4
    seg[t > spec.foot_height] = 3 + chunks
    return syn, seg


def _graph(syn, seg, **kw):
    from neuromesh.partition.merge import KindRule, build_part_graph
    from neuromesh.partition.topology import twin_halfedges

    m = syn.mesh
    f = np.asarray(m.faces, dtype=np.int64)
    v = np.asarray(m.vertices)
    sdf = np.full(len(f), 0.5)  # uniform: thickness cannot tell the foot from the soma
    rule = KindRule(**kw)
    return build_part_graph(v, f, twin_halfedges(f, len(v)), seg, 0, sdf, m.area_faces, rule=rule, min_faces=10)


@pytest.mark.parametrize("chunks", [1, 2])
def test_spine_with_a_thick_foot_is_one_spine(chunks):
    """D-15: a spine whose base is segmented as separate thick pieces comes out as one spine part
    (foot pieces included), attached to the soma."""
    syn, seg = _footed(chunks)
    g = _graph(syn, seg)
    assert Counter(g.kinds) == {"soma": 1, "dendrite": 2, "spine": 1}
    spine = g.kinds.index("spine")
    spine_segments = set(range(3, 4 + chunks))
    in_spine = np.isin(seg, list(spine_segments))
    assert (g.labels[in_spine] == spine).mean() > 0.97  # foot + neck + head
    assert g.parent[spine] == 0
    att = [s for s in g.junctions if s.kind == "attachment" and s.child == spine]
    assert len(att) == 1 and att[0].parent == 0


def test_dendrite_stub_with_a_spine_stays_a_dendrite():
    """A real (if short) dendrite branch carrying a spine is a process, not a spine base."""
    pytest.importorskip("manifold3d")
    from neuromesh.partition.synthetic import make_synthetic_neuron

    syn = make_synthetic_neuron(spine_positions=(), stubs=((90.0, 90.0, 1.0, 6.0),))
    axis, r, length = syn.stubs[0]
    c = syn.mesh.triangles_center
    rho_x = np.linalg.norm(c[:, 1:], axis=1)
    seg = np.zeros(len(c), dtype=np.int64)
    seg[(c[:, 0] > 0.95 * syn.soma_radius) & (rho_x < 1.05)] = 1
    seg[(c[:, 0] < -0.95 * syn.soma_radius) & (rho_x < 1.05)] = 2
    s = c @ axis
    rho = np.linalg.norm(c - s[:, None] * axis, axis=1)
    stub = (s > 0.95 * syn.soma_radius) & (rho < 1.05 * r)
    seg[stub] = 3
    tip = syn.soma_radius + length + 0.985 * r
    seg[(s > tip) & (rho < 0.6)] = 4
    g = _graph(syn, seg)
    assert Counter(g.kinds) == {"soma": 1, "dendrite": 3, "spine": 1}
    stub_part = np.bincount(g.labels[seg == 3]).argmax()
    spine_part = np.bincount(g.labels[seg == 4]).argmax()
    assert g.kinds[stub_part] == "dendrite" and g.kinds[spine_part] == "spine"
    assert g.parent[spine_part] == stub_part


def test_spine_below_min_area_joins_its_parent(synthetic, synthetic_sdf):
    """D-16: a spine smaller than spine_min_area_fraction of the surface merges into the part it
    attaches to, and each merge is logged with its location."""
    from neuromesh.partition import partition_mesh

    total = synthetic.mesh.area
    keep = partition_mesh(synthetic.mesh, cut_mode="edge", sdf=synthetic_sdf, spine_min_area_fraction=0.0)
    spines = [p for p in keep.parts if p.label == "spine"]
    assert len(spines) == 3
    smallest = min(p.area for p in spines) / total  # caps included: an upper bound
    r = partition_mesh(synthetic.mesh, cut_mode="edge", sdf=synthetic_sdf,
                       spine_min_area_fraction=1.5 * smallest)
    assert r.checks.ok, r.checks.failures
    assert Counter(p.label for p in r.parts)["spine"] < 3
    merged = [m for m in r.log["spine_merges"] if m["kind"] == "spine_below_min_area"]
    assert len(merged) == 3 - Counter(p.label for p in r.parts)["spine"]
    assert all(m["location"] is not None and m["parts"] for m in merged)
    assert Counter(p.label for p in r.parts)["dendrite"] == 2
    # each merged spine's faces went to the part it was attached to
    attach = {j.parts[1]: j.parts[0] for j in keep.junctions if j.kind == "attachment"}
    for s in spines:
        now = np.bincount(r.face_parts[keep.face_parts == s.id]).argmax()
        if r.parts[now].label == "spine":
            continue
        parent_now = np.bincount(r.face_parts[keep.face_parts == attach[s.id]]).argmax()
        assert now == parent_now


def test_spines_never_share_a_boundary(synthetic_partition):
    result, out = synthetic_partition
    assert result.checks.spines_separate
    from neuromesh.partition import check_output_dir

    assert check_output_dir(out).spines_separate


def test_check_fails_when_two_spines_touch(tmp_path, synthetic_partition):
    """Relabel the dendrite under a spine as spine in parts.json: the check must fail."""
    import shutil

    from neuromesh.partition import check_output_dir

    _, out = synthetic_partition
    bad = tmp_path / "bad"
    shutil.copytree(out, bad)
    parts = json.loads((bad / "parts.json").read_text())
    junctions = json.loads((bad / "junctions.json").read_text())["junctions"]
    labels = {p["id"]: p["label"] for p in parts["parts"]}
    j = next(j for j in junctions if labels[j["parts"][1]] == "spine" and labels[j["parts"][0]] == "dendrite")
    for p in parts["parts"]:
        if p["id"] == j["parts"][0]:
            p["label"] = "spine"
    (bad / "parts.json").write_text(json.dumps(parts))
    rep = check_output_dir(bad)
    assert not rep.ok and not rep.spines_separate
    assert any("spine" in f and "touch" in f for f in rep.failures)


@pytest.mark.slow
def test_labels_agree_with_the_persons_hint_on_clear_cases(tmp_path):
    """The person's labels for cell_wrapped_simplified_1cc.obj are a hint (D-17), so only robust
    facts are tested: anatomy counts, the clear thin multi-part chains are one spine each,
    and most clear spines are spines."""
    mesh_path = CGAL_OUTPUT / "cell_wrapped_simplified_1cc.obj"
    if not (LABELS.exists() and (LABELLED_RUN / "segment.seg").exists() and mesh_path.exists()):
        pytest.skip("person's labels, the labelled run or the mesh are not available")
    from neuromesh.partition import load_mesh, partition_mesh
    from neuromesh.partition.io import read_seg

    mesh, _ = load_mesh(mesh_path)
    r = partition_mesh(mesh, cut_mode="edge")
    assert r.checks.ok, r.checks.failures
    kinds = Counter(p.label for p in r.parts)
    assert kinds["soma"] == 1
    assert 60 <= kinds["spine"] <= 90
    big = [p for p in r.parts if p.label == "dendrite" and p.area > 0.02 * sum(q.area for q in r.parts)]
    assert len(big) == 5
    old = read_seg(LABELLED_RUN / "segment.seg", len(mesh.faces))
    person = {p["id"]: p["label"] for p in json.loads(LABELS.read_text())["parts"]}
    new_label = np.array([p.label for p in r.parts])[r.face_parts]

    # thin multi-part chains the person marked as one spine each; [21, 25, 30, 31, 121] is left
    # out: as a whole it is longer than the spine length limit and reaches the field of view
    for chain in ([6, 23, 27, 28], [10, 24, 29, 33, 117], [22, 26, 32]):
        new = r.face_parts[np.isin(old, chain)]
        part = np.bincount(new).argmax()
        assert r.parts[part].label == "spine" and (new == part).mean() > 0.9, chain
    clear_spines = [i for i, lab in person.items() if lab == "spine"]
    agree = [Counter(new_label[old == i]).most_common(1)[0][0] == "spine" for i in clear_spines]
    assert np.mean(agree) > 0.85


# ----------------------------------------------------------------- review round 1 (F-1 .. F-4)


def _kinds(n, area, shared, **kw):
    from neuromesh.partition.merge import structure_kinds

    area = np.asarray(area, dtype=float)
    return structure_kinds(n, 0, area, 0.025 * area.sum(), None, None, shared, **kw)[0]


def test_dendrite_path_is_the_widest_not_the_fewest_hops():
    """F-1: soma 0, spine S=1 touching soma and trunk through narrow necks, dendrite root R=2
    (small), trunk P=3 (a process).  The path to P runs through the wide root, not the spine."""
    shared = {(0, 1): 5, (0, 2): 40, (2, 3): 40, (1, 3): 5}
    assert _kinds(4, [50, 0.5, 1, 48.5], shared) == ["soma", "spine", "dendrite", "dendrite"]


def test_dendrite_path_through_a_two_chunk_root():
    """F-1 variant: the root is two chunks (soma-R1-R2-P), one hop longer than via the spine."""
    shared = {(0, 1): 5, (0, 2): 40, (2, 3): 40, (3, 4): 40, (1, 4): 5}
    assert _kinds(5, [50, 0.5, 0.5, 0.5, 48.5], shared) == ["soma", "spine", "dendrite", "dendrite", "dendrite"]


def test_group_too_big_for_a_spine_becomes_dendrite():
    """Each of parts 1 and 2 is spine-sized, but together they exceed the area limit."""
    shared = {(0, 1): 10, (1, 2): 10, (0, 3): 5}
    area = [96, 1.5, 1.5, 1.0]  # limit 2.5
    assert _kinds(4, area, shared) == ["soma", "dendrite", "dendrite", "spine"]


def test_forced_spine_stays_spine_and_the_path_avoids_it():
    """A small part relabelled spine on a handle (``spine_only``) is never dendrite; the
    dendrite path routes around it if it can."""
    shared = {(0, 1): 40, (1, 3): 40, (0, 2): 10, (2, 3): 10}
    area = np.array([50, 1, 1, 48.0])
    only = np.array([False, True, False, False])
    assert _kinds(4, area, shared, spine_only=only) == ["soma", "spine", "dendrite", "dendrite"]


def test_attachment_neighbour_prefers_the_widest_contact():
    """F-2: a merged spine whose wide foot sits on the soma (0) and whose head touches a
    dendrite (5) through a small loop attaches to the soma, through its smallest soma loop."""
    from neuromesh.partition.merge import attachment_neighbour

    cands = [(5, 12, 1.0e4), (0, 90, 1.0e6), (0, 30, 2.0e5)]
    assert attachment_neighbour(cands) == (0, 2)
    assert attachment_neighbour([(3, 10, 5.0), (3, 10, 4.0)]) == (3, 1)  # one neighbour: smallest loop


def _footed_spine_touching_a_dendrite():
    """Soma (radius 5) with a spine on a wide foot along +z whose head touches a thin
    dendrite running up beside it, and a long dendrite below (so the spine is spine-sized);
    segmented by hand: soma, thin dendrite, foot, neck + head, long dendrite."""
    pytest.importorskip("manifold3d")
    import trimesh
    from manifold3d import Manifold

    # the foot clears the thin dendrite by 0.1, the head overlaps it by 0.1
    foot_r, foot_h, neck_r, neck_l, head_r = 0.6, 1.2, 0.2, 1.4, 0.8
    dend_r, dend_y = 0.5, 1.2
    body = Manifold.sphere(5.0, 96)
    body += Manifold.cylinder(foot_h + 0.5, foot_r, foot_r, 48).translate([0, 0, 4.5])
    body += Manifold.cylinder(neck_l + 0.5 + head_r * 0.5, neck_r, neck_r, 24).translate([0, 0, 5 + foot_h - 0.5])
    head_z = 5 + foot_h + neck_l + head_r * 0.8
    body += Manifold.sphere(head_r, 48).translate([0, 0, head_z])
    body += Manifold.cylinder(17.0, dend_r, dend_r, 32).translate([0, dend_y, 3.0])
    body += Manifold.cylinder(40.0, 1.5, 1.5, 48).translate([0, 0, -44.0])  # a long dendrite below
    m = body.refine_to_length(0.25).to_mesh()
    mesh = trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts), process=True)
    assert mesh.is_watertight and len(mesh.split(only_watertight=False)) == 1
    c = mesh.triangles_center
    seg = np.zeros(len(c), dtype=np.int64)
    rho_d = np.hypot(c[:, 0], c[:, 1] - dend_y)
    rho_s = np.hypot(c[:, 0], c[:, 1])
    seg[(np.abs(rho_d - dend_r) < 0.02) & (c[:, 2] > 4.0)] = 1  # dendrite wall
    seg[(c[:, 2] < -4.0) & (rho_s < 1.52)] = 4  # long dendrite below
    seg[(c[:, 2] > 20.0 - 0.01)] = 1  # dendrite top cap
    seg[(rho_s < foot_r + 0.02) & (c[:, 2] > 4.9) & (c[:, 2] <= 5 + foot_h) & (seg == 0)] = 2  # foot
    seg[(c[:, 2] > 5 + foot_h) & (rho_s < head_r + 0.05) & (seg == 0)] = 3  # neck + head
    return mesh, seg


def test_merged_spine_attaches_through_its_base_not_an_incidental_touch():
    """F-2: the footed soma spine (foot + neck + head) whose head touches a dendrite is one
    spine with parent soma; the head-dendrite loop is a contact."""
    from neuromesh.partition.merge import build_part_graph
    from neuromesh.partition.topology import twin_halfedges

    mesh, seg = _footed_spine_touching_a_dendrite()
    f = np.asarray(mesh.faces, dtype=np.int64)
    v = np.asarray(mesh.vertices)
    g = build_part_graph(v, f, twin_halfedges(f, len(v)), seg, 0, np.full(len(f), 0.5), mesh.area_faces,
                         min_faces=10)
    assert Counter(g.kinds) == {"soma": 1, "dendrite": 2, "spine": 1}
    spine = g.kinds.index("spine")
    dend = int(np.bincount(g.labels[seg == 1]).argmax())
    assert (g.labels[np.isin(seg, [2, 3])] == spine).mean() > 0.97  # foot + neck + head
    assert g.parent[spine] == 0
    con = [s for s in g.junctions if s.kind == "contact"]
    assert any({s.parent, s.child} == {dend, spine} for s in con)


def test_d16_keeps_spines_with_a_tunnel():
    """F-3: with a threshold above every spine, the plain spine joins its dendrite but the
    handle spine (two necks, a tunnel) is kept, so no tunnel moves into the dendrite."""
    pytest.importorskip("manifold3d")
    from neuromesh.partition import partition_mesh
    from neuromesh.partition.synthetic import make_synthetic_neuron

    syn = make_synthetic_neuron(spine_positions=((+1, 11.0, 0.0),), handle_spines=((+1, 16.0, 90.0),))
    r = partition_mesh(syn.mesh, cut_mode="edge", spine_min_area_fraction=0.05)
    assert r.checks.ok, r.checks.failures
    assert r.checks.no_tunnel_moved
    assert Counter(p.label for p in r.parts)["spine"] == 1
    kept = [c for c in r.log["spine_merges"] if c["kind"] == "spine_below_min_area_kept"]
    assert len(kept) == 1 and "loops" in kept[0]["reason"]
    assert r.checks.contacts == 1


def test_tunnel_check_fails_when_d16_merges_a_handle_spine(monkeypatch):
    """The check behind F-3 fails on the reviewer's repro when the skip is switched off."""
    pytest.importorskip("manifold3d")
    from neuromesh.partition import merge as M
    from neuromesh.partition import partition_mesh
    from neuromesh.partition.synthetic import make_synthetic_neuron

    def merge_all(self, loops, kinds):  # PR #2 head: merge through the smallest loop, no skips
        area = np.bincount(self.labels, weights=self.face_areas, minlength=len(kinds))
        limit = self.rule.spine_min_area_fraction * float(self.face_areas.sum())
        best = {}
        for part, loop, nb in loops:
            if kinds[part] == M.SPINE and area[part] < limit:
                a = M._loop_area(self.vertices, loop.vertices)
                if part not in best or a < best[part][0]:
                    best[part] = (a, int(nb[0]))
        for part, (_, target) in sorted(best.items()):
            self.small_spine_faces[self.labels == part] = True
            self.merge(part, target, "spine_below_min_area")
        return bool(best)

    monkeypatch.setattr(M._Regularizer, "merge_small_spines", merge_all)
    syn = make_synthetic_neuron(spine_positions=((+1, 11.0, 0.0),), handle_spines=((+1, 16.0, 90.0),))
    r = partition_mesh(syn.mesh, cut_mode="edge", spine_min_area_fraction=0.05)
    assert not r.checks.no_tunnel_moved and not r.checks.ok
    assert any("tunnel" in f for f in r.checks.failures)


def test_patch_genus():
    import trimesh

    from neuromesh.partition.merge import patch_genus

    assert patch_genus(trimesh.creation.icosphere(2).faces) == 0
    assert patch_genus(trimesh.creation.torus(2, 0.5).faces) == 1
    sphere = trimesh.creation.icosphere(2)
    assert patch_genus(sphere.faces[sphere.triangles_center[:, 2] > 0]) == 0  # a disk
    # faces in an order where the face of edge row k is not k // 3 (regression)
    rng = np.random.default_rng(1)
    assert patch_genus(sphere.faces[rng.permutation(len(sphere.faces))]) == 0
    two = np.vstack([sphere.faces, sphere.faces + len(sphere.vertices)])
    assert patch_genus(two) == 0  # two spheres
    # F-7: vertex pinches are not handles
    assert patch_genus([[0, 1, 2], [0, 3, 4]]) == 0  # bowtie: two triangles sharing one vertex
    disk = sphere.faces[sphere.triangles_center[:, 2] > 0]
    bnd = np.unique(sphere.faces[sphere.triangles_center[:, 2] <= 0].reshape(-1))
    v_rim = int(np.intersect1d(np.unique(disk.reshape(-1)), bnd)[0])  # a vertex on the disk's rim
    n = len(sphere.vertices)
    touching = np.vstack([disk, [[v_rim, n, n + 1]]])  # a triangle touching the rim at one vertex
    assert patch_genus(touching) == 0
    holed_torus = trimesh.creation.torus(2, 0.5)
    assert patch_genus(holed_torus.faces[1:]) == 1  # a torus with one face removed


FOV_BOX = (-40.0, -10.0, -10.0, 18.5, 10.0, 3.2)


def _fov_clipped(handle: bool = False):
    """The synthetic neuron clipped by the field-of-view box ``FOV_BOX``: the +x dendrite is cut
    flat at x = 18.5 (a flat end cap) and the box top z = 3.2 cuts the head of the spine at
    x = 17 (a real spine that reaches the box).  Segmented by hand: soma, dendrites, one part per
    spine, and a rim piece of the +x dendrite's cut end (the flat cap above y = 0.3 and a
    0.4-wide strip of the dendrite wall next to it), as a low SDF along the rim gives.
    ``handle``: a small ring through the wall inside the rim piece, so the piece has a tunnel."""
    pytest.importorskip("manifold3d")
    import trimesh
    from manifold3d import CrossSection, Manifold, Mesh

    from neuromesh.partition.synthetic import make_synthetic_neuron

    syn = make_synthetic_neuron()
    m = syn.mesh
    body = Manifold(Mesh(vert_properties=np.asarray(m.vertices, np.float32), tri_verts=np.asarray(m.faces, np.uint32)))
    lo, hi = np.array(FOV_BOX[:3]), np.array(FOV_BOX[3:])
    body = (body ^ Manifold.cube((hi - lo).tolist()).translate(lo.tolist())).refine_to_length(0.25)
    if handle:  # ring around z, centred on the wall point (18.25, 1, 0): half of it sticks out
        ring = Manifold.revolve(CrossSection.circle(0.05, 16).translate([0.15, 0.0]), 32)
        body = body + ring.translate([18.25, 1.0, 0.0])
    clipped = body.to_mesh()
    mesh = trimesh.Trimesh(np.asarray(clipped.vert_properties)[:, :3], np.asarray(clipped.tri_verts), process=True)
    c = mesh.triangles_center
    rho_x = np.linalg.norm(c[:, 1:], axis=1)
    seg = np.zeros(len(c), dtype=np.int64)
    shaft = (np.abs(c[:, 0]) > 0.95 * syn.soma_radius) & (rho_x < 1.05 * syn.dendrite_radius)
    seg[shaft & (c[:, 0] > 0)] = 1
    seg[shaft & (c[:, 0] < 0)] = 2
    spine = (np.abs(c[:, 0]) > syn.soma_radius) & (rho_x >= 1.05 * syn.dendrite_radius)
    bases = np.array([s.base for s in syn.spines])
    seg[spine] = 3 + np.argmin(np.linalg.norm(c[spine, None, :] - bases[None], axis=2), axis=1)
    rim = 3 + len(bases)
    seg[(seg != 0) & (c[:, 0] > 18.5 - 0.4) & (c[:, 1] > 0.3)] = rim
    return syn, mesh, seg, rim


def _fov_graph(mesh, seg, **kw):
    from neuromesh.partition.merge import KindRule, build_part_graph
    from neuromesh.partition.topology import twin_halfedges

    f = np.asarray(mesh.faces, dtype=np.int64)
    v = np.asarray(mesh.vertices)
    return build_part_graph(v, f, twin_halfedges(f, len(v)), seg, 0, np.full(len(f), 0.5), mesh.area_faces,
                            rule=KindRule(**kw), min_faces=10)


@pytest.mark.parametrize("fov_box", [None, "auto", FOV_BOX])
def test_fov_cap_rim_piece_joins_its_dendrite(fov_box):
    """D-20: with a field-of-view box ("auto" or given), a spine-labelled rim piece of a
    dendrite's flat cut end (it reaches the box and has no neck) joins the dendrite; a real
    spine whose head the box cuts keeps its neck and stays a spine.  Off by default: the rim
    piece stays a spine."""
    from neuromesh.partition.pipeline import _tunnels_moved

    syn, mesh, seg, rim = _fov_clipped()
    g = _fov_graph(mesh, seg, fov_box=fov_box)

    def part(s):
        return np.bincount(g.labels[seg == s]).argmax()

    dendrite = part(1)
    clipped_spine = part(3 + 1)  # spine at x = 17, head cut by the box top
    assert g.kinds[dendrite] == "dendrite"
    assert g.kinds[clipped_spine] == "spine" and g.parent[clipped_spine] == dendrite
    merged = [c for c in g.report.cases if c["kind"] == "fov_cap_merged"]
    if fov_box is None:
        assert g.kinds[part(rim)] == "spine" and not merged
        assert Counter(g.kinds)["spine"] == 4
    else:
        assert part(rim) == dendrite
        assert len(merged) == 1 and merged[0]["location"] is not None and merged[0]["opening"] >= 0.5
        assert Counter(g.kinds)["spine"] == 3
        assert g.small_spine_faces[seg == rim].mean() > 0.9
    assert _tunnels_moved(np.asarray(mesh.faces), g) == []


def test_fov_cap_with_a_tunnel_stays_a_spine():
    """D-20 keeps a neckless piece at the box that has a tunnel (D-9: tunnels occur only in
    spines), logged once as fov_cap_kept with the reason and its opening ratio."""
    syn, mesh, seg, rim = _fov_clipped(handle=True)
    g = _fov_graph(mesh, seg, fov_box="auto")
    piece = np.bincount(g.labels[seg == rim]).argmax()
    assert g.kinds[piece] == "spine"
    kept = [c for c in g.report.cases if c["kind"] == "fov_cap_kept"]
    assert len(kept) == 1 and "genus" in kept[0]["reason"] and kept[0]["opening"] >= 0.5
    assert not [c for c in g.report.cases if c["kind"] == "fov_cap_merged"]


@pytest.mark.parametrize("box, margin, message", [
    ((18.5, 10.0, 3.2, -40.0, -10.0, -10.0), 0.01, "must be below"),  # corners swapped
    ((-40.0, -10.0, float("nan"), 18.5, 10.0, 3.2), 0.01, "finite"),
    ((0.0, 0.0, 0.0, 0.0185, 0.01, 0.0032), 0.01, "outside fov_box"),  # wrong units
    ((-40.0, -10.0, -10.0, 18.5), 0.01, "6 finite numbers"),
    ("bbox", 0.01, "'auto'"),
    ("auto", -0.1, "fov_margin"),
])
def test_bad_fov_box_is_rejected(box, margin, message):
    """D-20: a box that would make every part touch it (swapped, not finite, not holding the
    mesh) or a negative margin stops the run with a clear error."""
    from neuromesh.partition.merge import FovBoxError, resolve_fov_box

    v = np.array([[-28.0, -5.0, -5.0], [18.5, 5.0, 3.2]])
    with pytest.raises(FovBoxError, match=message):
        resolve_fov_box(v, box, margin)
    resolve_fov_box(v, FOV_BOX, 0.01)  # the good box passes
