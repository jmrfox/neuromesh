"""End-to-end checks on the synthetic neuron, in both cut modes."""

import json
from collections import Counter

import numpy as np
import pytest

from neuromesh.partition import check_output_dir


def test_anatomy_labels(synthetic_partition, synthetic):
    result, _ = synthetic_partition
    kinds = Counter(p.label for p in result.parts)
    assert kinds["soma"] == 1
    assert kinds["spine"] == len(synthetic.spines)
    assert kinds["dendrite"] == 2
    soma = result.parts[0]
    assert soma.label == "soma"
    # the soma part contains the soma centre region: it is the thickest part
    assert soma.mean_sdf == max(p.mean_sdf for p in result.parts)


def test_requirements_r3_to_r7_on_saved_files(synthetic_partition):
    result, out = synthetic_partition
    rep = check_output_dir(out)
    assert rep.ok, rep.failures
    assert result.checks.ok, result.checks.failures


def test_junction_records(synthetic_partition):
    _, out = synthetic_partition
    data = json.loads((out / "junctions.json").read_text())["junctions"]
    parts = json.loads((out / "parts.json").read_text())["parts"]
    assert len(data) == len(parts) - 1
    for rec in data:
        parent, child = rec["parts"]
        assert parent < child  # parents are numbered before children
        assert np.isclose(rec["equivalent_radius"], np.sqrt(rec["area"] / np.pi))
        assert rec["mode"] in ("plane", "edge")
        assert rec["kind"] == "attachment"  # genus 0: no contacts


def test_spine_junctions_sit_on_the_necks(synthetic_partition, synthetic):
    result, _ = synthetic_partition
    spine_parts = {p.id for p in result.parts if p.label == "spine"}
    spine_junctions = [j for j in result.junctions if j.parts[1] in spine_parts]
    assert len(spine_junctions) == len(synthetic.spines)
    for spec in synthetic.spines:
        # nearest junction to this neck
        d = [np.linalg.norm(j.point - spec.base) for j in spine_junctions]
        j = spine_junctions[int(np.argmin(d))]
        # X lies on the neck axis, between the dendrite and the head
        rel = j.point - spec.base
        along = float(rel @ spec.axis)
        off_axis = np.linalg.norm(rel - along * spec.axis)
        assert off_axis < 0.5 * spec.neck_radius
        assert -0.5 < along < spec.neck_length
        # the cut is a cross-section of the neck
        assert abs(j.equivalent_radius - spec.neck_radius) < 0.35 * spec.neck_radius
        assert abs(float(j.normal @ spec.axis)) > 0.9
        assert float(j.normal @ spec.axis) > 0  # parent (dendrite) -> child (spine)


def test_dendrite_junctions_near_soma(synthetic_partition, synthetic):
    result, _ = synthetic_partition
    soma_junctions = [j for j in result.junctions if j.parts[0] == 0]
    dend = [j for j in soma_junctions if result.parts[j.parts[1]].label == "dendrite"]
    assert len(dend) == 2
    for j in dend:
        assert abs(abs(j.point[0]) - synthetic.soma_radius) < 1.5
        assert np.linalg.norm(j.point[1:]) < 0.3 * synthetic.dendrite_radius
        assert abs(j.equivalent_radius - synthetic.dendrite_radius) < 0.3 * synthetic.dendrite_radius
        assert np.sign(j.normal[0]) == np.sign(j.point[0])  # points out of the soma


def test_volume_is_conserved(synthetic_partition):
    result, _ = synthetic_partition
    total = sum(p.volume for p in result.parts)
    assert abs(total - result.input_volume) / result.input_volume < 1e-9


def test_outputs_written(synthetic_partition):
    result, out = synthetic_partition
    names = {p.name for p in (out / "parts").iterdir()}
    assert names == {p.filename for p in result.parts}
    assert "part_000_soma.obj" in names
    seg = (out / "segment.seg").read_text().splitlines()
    assert seg[0] == "# neuromesh-seg v1" and seg[1] == f"faces {len(result.face_parts)}"
    log = (out / "partition_log.txt").read_text()
    assert "checks PASS" in log


def test_invalid_cut_mode(synthetic):
    from neuromesh.partition import partition_mesh

    with pytest.raises(ValueError, match="cut_mode"):
        partition_mesh(synthetic.mesh, cut_mode="curvy")


def test_plane_mode_cuts_are_flat(synthetic_partition):
    result, _ = synthetic_partition
    if result.options.cut_mode != "plane":
        pytest.skip("plane mode only")
    # every synthetic junction has a clean cross-section: no fallbacks
    assert all(j.mode == "plane" for j in result.junctions), [j.fallback_reason for j in result.junctions]
    for j in result.junctions:
        assert j.planarity_rms < 1e-9
        tri = j.cap_triangles
        assert len(tri) > 0


def test_plane_caps_match_neck_radius(synthetic_partition, synthetic):
    result, _ = synthetic_partition
    if result.options.cut_mode != "plane":
        pytest.skip("plane mode only")
    spine_ids = {p.id for p in result.parts if p.label == "spine"}
    r = synthetic.spines[0].neck_radius
    for j in result.junctions:
        if j.parts[1] in spine_ids:
            # a flat cut across a cylinder of radius r (polygonal, 24 sides)
            assert 0.95 * r < j.equivalent_radius < 1.05 * r


@pytest.fixture(scope="module", params=["edge", "plane"])
def handle_partition(request):
    """A spine with two necks to one head: a tunnel through the spine (D-9)."""
    pytest.importorskip("manifold3d")
    from neuromesh.partition import partition_mesh
    from neuromesh.partition.synthetic import make_synthetic_neuron

    syn = make_synthetic_neuron(spine_positions=((+1, 11.0, 0.0),), handle_spines=((+1, 16.0, 90.0),))
    return syn, partition_mesh(syn.mesh, cut_mode=request.param)


def test_handle_spine_stays_one_spine_with_a_contact(handle_partition):
    syn, result = handle_partition
    assert result.checks.ok, result.checks.failures
    assert Counter(p.label for p in result.parts) == {"soma": 1, "dendrite": 2, "spine": 2}
    att = [j for j in result.junctions if j.kind == "attachment"]
    con = [j for j in result.junctions if j.kind == "contact"]
    assert len(att) == len(result.parts) - 1
    assert len(con) == 1
    assert result.checks.contacts == 1
    # the contact joins the handle spine to its dendrite, at the second neck
    spec = syn.spines[1]
    c = con[0]
    assert result.parts[c.parts[1]].label == "spine"
    assert np.linalg.norm(c.point - spec.second_base) < 0.6
    # the attachment of that spine is its other neck
    a = next(j for j in att if j.parts[1] == c.parts[1])
    assert np.linalg.norm(a.point - spec.base) < 0.6
    assert a.area <= c.area  # attachment = smallest cap


def test_contact_caps_are_shared(handle_partition):
    _, result = handle_partition
    c = next(j for j in result.junctions if j.kind == "contact")
    parent, child = (result.parts[i] for i in c.parts)
    s0, n0 = parent.caps[c.id]
    s1, n1 = child.caps[c.id]
    tp = parent.mesh.vertices[parent.mesh.faces[s0 : s0 + n0]]
    tc = child.mesh.vertices[child.mesh.faces[s1 : s1 + n1]]
    # identical triangles (same vertex sets) ...
    def key(t):
        return tuple(sorted(tuple(v) for v in t))

    assert sorted(map(key, tp)) == sorted(map(key, tc))
    # ... facing opposite ways
    np.testing.assert_allclose(
        np.cross(tp[:, 1] - tp[:, 0], tp[:, 2] - tp[:, 0]).sum(0),
        -np.cross(tc[:, 1] - tc[:, 0], tc[:, 2] - tc[:, 0]).sum(0), atol=1e-12)


def test_small_part_on_a_handle_becomes_a_spine():
    """Tunnels occur only in spines (D-9.4): with the thinness rule switched off,
    no part is thin, yet the small part on a handle is still relabelled spine,
    while the ordinary spines (no handle) stay dendrite."""
    pytest.importorskip("manifold3d")
    from neuromesh.partition import partition_mesh
    from neuromesh.partition.synthetic import make_synthetic_neuron

    syn = make_synthetic_neuron(spine_positions=((+1, 11.0, 0.0),), handle_spines=((+1, 16.0, 90.0),))
    result = partition_mesh(syn.mesh, cut_mode="edge", spine_sdf_percentile=0, label_rule="sdf")
    assert result.checks.ok, result.checks.failures
    spines = [p for p in result.parts if p.label == "spine"]
    assert len(spines) == 1
    assert result.log["regularize_dendrites_relabelled_spine"] == 1
    assert [c["kind"] for c in result.log["handle_cases"]] == ["handle_small_part_relabelled_spine"]
    con = [j for j in result.junctions if j.kind == "contact"]
    assert len(con) == 1 and con[0].parts[1] == spines[0].id


def test_segment_seg_empty_part_is_reported():
    """S-7: a part that can't get a face in segment.seg is listed, not silent."""
    from neuromesh.partition.cut import MeshState
    from neuromesh.partition.pipeline import _labels_on_input

    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=float)
    # One input face split into two pieces, one per part. Whichever part gets it,
    # the owner has no other face to give up, so the other part stays empty.
    f = np.array([[0, 1, 2], [1, 3, 2]])
    st = MeshState(v, f, np.array([0, 1]))
    st.origin = np.array([0, 0])  # both pieces come from input face 0
    empty = []
    out = _labels_on_input(st, 1, empty)
    assert out.tolist() == [0] or out.tolist() == [1]
    assert len(empty) == 1
