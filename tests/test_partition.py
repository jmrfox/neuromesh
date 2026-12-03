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
