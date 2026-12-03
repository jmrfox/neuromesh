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
# The person's part labels (a hint, D-17) and the run they label; the test skips without them.
LABELS = Path(os.environ.get("NEUROMESH_PART_LABELS", SESSION / "labels" / "part_labels_wrapped_v1.json"))
LABELLED_RUN = LABELS.parent.parent / "viz" / "wrapped_plane_sdf"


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
