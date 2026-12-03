"""Plane-cut locality (review F-1) and the forced fallback paths (F-3)."""

import numpy as np
import pytest

from neuromesh.partition import partition_mesh


@pytest.fixture(scope="module")
def touching_heads():
    """Two spines whose heads touch (review F-1 / F-4): the plane used to slide
    up into the heads and hand both necks to the dendrite."""
    pytest.importorskip("manifold3d")
    from neuromesh.partition.sdf import compute_sdf
    from neuromesh.partition.synthetic import make_synthetic_neuron

    syn = make_synthetic_neuron(spine_positions=((+1, 11.0, 0.0), (+1, 11.9, 0.0), (-1, 14.0, 200.0)))
    sdf = compute_sdf(syn.mesh).values
    edge = partition_mesh(syn.mesh, cut_mode="edge", sdf=sdf)
    plane = partition_mesh(syn.mesh, cut_mode="plane", sdf=sdf)
    return syn, edge, plane


def test_plane_cuts_keep_part_volumes_close_to_edge_mode(touching_heads):
    _, edge, plane = touching_heads
    assert plane.checks.ok, plane.checks.failures
    for pe, pp in zip(edge.parts, plane.parts):
        assert pe.label == pp.label
        assert 0.75 <= pp.volume / pe.volume <= 1.25, (pp.id, pp.label, pp.volume / pe.volume)


def test_touching_head_necks_stay_in_a_spine(touching_heads):
    syn, _, plane = touching_heads
    centres = syn.mesh.triangles_center
    labels = {p.id: p.label for p in plane.parts}
    for spec in syn.spines[:2]:
        mid = spec.base + spec.axis * spec.neck_length / 2
        f = int(np.argmin(np.linalg.norm(centres - mid, axis=1)))
        assert labels[int(plane.face_parts[f])] == "spine"


def test_rejected_slide_is_logged(touching_heads):
    _, _, plane = touching_heads
    reasons = [j.fallback_reason for j in plane.junctions if j.mode == "edge"]
    assert any("volume by" in r or "of the old loop's area" in r for r in reasons), reasons
