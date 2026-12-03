"""Mixed-part warnings (D-13) and the spine length limit (QA Q-5)."""

import numpy as np
import pytest

from neuromesh.partition import partition_mesh

pytest.importorskip("manifold3d")


def _run(mode="plane", **kw):
    from neuromesh.partition.synthetic import make_synthetic_neuron

    syn = make_synthetic_neuron(**kw)
    return syn, partition_mesh(syn.mesh, cut_mode=mode)


def _part_at(syn, result, point):
    f = int(np.argmin(np.linalg.norm(syn.mesh.triangles_center - point, axis=1)))
    return int(result.face_parts[f])


def test_default_synthetic_has_no_warnings():
    _, r = _run()
    assert r.checks.ok and r.checks.warnings == []
    assert "mixed_part_warnings 0" in r.log_text()


@pytest.mark.parametrize("mode", ["edge", "plane"])
def test_spine_near_soma_merged_into_a_dendrite_is_flagged(mode):
    syn, r = _run(mode, spine_positions=((+1, 5.3, 0.0), (+1, 11.0, 0.0)))
    assert r.checks.ok  # the checks pass: only the detector sees it
    spine = syn.spines[0]
    part = _part_at(syn, r, spine.base + spine.axis * spine.neck_length / 2)
    flagged = {(w["part"], w["signal"]) for w in r.mixed_part_warnings}
    assert r.parts[part].label == "dendrite"
    assert (part, "thin_region_in_dendrite") in flagged
    assert any(w.startswith(f"part {part} (dendrite) thin_region_in_dendrite") for w in r.checks.warnings)


def test_touching_heads_dendrite_tip_spines_are_flagged():
    syn, r = _run("edge", spine_positions=((+1, 11.0, 0.0), (+1, 11.9, 0.0), (-1, 14.0, 200.0)))
    assert r.checks.ok
    v = np.asarray(syn.mesh.vertices)
    tip = v[np.argmin(v[:, 0])]  # end of the -x dendrite
    part = _part_at(syn, r, tip)
    flagged = {w["part"] for w in r.mixed_part_warnings}
    assert r.parts[part].label == "spine"
    assert part in flagged
    spine_parts_near_tip = {p.id for p in r.parts if p.label == "spine"
                            and np.linalg.norm(p.mesh.vertices.mean(0) - tip) < 2.0}
    assert spine_parts_near_tip <= flagged
    assert "mixed_part_warnings" in r.log_text()


def test_warnings_do_not_fail_the_checks():
    _, r = _run("edge", spine_positions=((+1, 5.3, 0.0), (+1, 11.0, 0.0)))
    assert r.checks.warnings and r.checks.ok and not r.checks.failures


def test_spine_length_limit():
    from neuromesh.partition.synthetic import make_synthetic_neuron

    m = make_synthetic_neuron().mesh
    off = partition_mesh(m, cut_mode="edge", spine_max_length=None)
    tight = partition_mesh(m, cut_mode="edge", spine_max_length=0.1)  # 0.5 units: shorter than any spine
    assert sum(p.label == "spine" for p in off.parts) == 3
    assert sum(p.label == "spine" for p in tight.parts) == 0
    assert tight.log["too_long_for_spine"] == 3
    assert "soma radii" in tight.log["spine_rule"]


def test_spine_max_length_zero_means_no_limit_in_python_too():
    from neuromesh.partition.synthetic import make_synthetic_neuron

    m = make_synthetic_neuron().mesh
    for off in (0, 0.0, -1.0, None):
        r = partition_mesh(m, cut_mode="edge", spine_max_length=off)
        assert sum(p.label == "spine" for p in r.parts) == 3, off
        assert r.log["too_long_for_spine"] == 0
        assert "soma radii" not in r.log["spine_rule"]


def test_tunnel_in_a_dendrite_is_a_warning_not_a_failure():
    """F-9 (D-13): a dendrite part with a handle gets a tunnel_in_non_spine warning with its
    count; the soma (genus 0) does not; nothing fails."""
    import trimesh

    from neuromesh.partition.mixed import detect_mixed_parts

    sphere = trimesh.creation.icosphere(3)
    torus = trimesh.creation.torus(3.0, 0.6)
    torus.apply_translation([10.0, 0, 0])
    v = np.vstack([sphere.vertices, torus.vertices])
    f = np.vstack([sphere.faces, torus.faces + len(sphere.vertices)])
    labels = np.r_[np.zeros(len(sphere.faces), int), np.ones(len(torus.faces), int)]
    sdf = np.full(len(f), 0.5)
    w = detect_mixed_parts(v, f, labels, sdf, ["soma", "dendrite"], {1: 0}, np.stack([v.min(0), v.max(0)]))
    tun = [x for x in w if x["signal"] == "tunnel_in_non_spine"]
    assert [(x["part"], x["tunnels"]) for x in tun] == [(1, 1)]


def test_tunnel_count_is_logged(synthetic_partition):
    result, _ = synthetic_partition
    assert result.log["tunnels_in_non_spine"] == 0  # the synthetic neuron has no tunnels
    assert result.checks.ok
