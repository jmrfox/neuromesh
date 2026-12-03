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
    """All three spines, including spine 2, whose edge loop sits on a flared foot
    about 5x the neck's section (review F-5): its neck must not go to the dendrite."""
    syn, _, plane = touching_heads
    centres = syn.mesh.triangles_center
    labels = {p.id: p.label for p in plane.parts}
    assert len(syn.spines) == 3
    for spec in syn.spines:
        mid = spec.base + spec.axis * spec.neck_length / 2
        f = int(np.argmin(np.linalg.norm(centres - mid, axis=1)))
        assert labels[int(plane.face_parts[f])] == "spine"


def test_third_spine_is_cut_flat_at_its_neck(touching_heads):
    syn, edge, plane = touching_heads
    spec = syn.spines[2]
    centres = syn.mesh.triangles_center
    f = int(np.argmin(np.linalg.norm(centres - (spec.base + spec.axis * spec.neck_length / 2), axis=1)))
    part = int(plane.face_parts[f])
    j = next(j for j in plane.junctions if j.parts[1] == part and j.kind == "attachment")
    assert j.mode == "plane"
    assert abs(j.equivalent_radius - spec.neck_radius) < 0.05 * spec.neck_radius
    up = float((np.asarray(j.point) - spec.base) @ spec.axis)
    assert 0.0 <= up < 0.5 * spec.neck_length  # X near the neck base, not at the head
    assert 0.9 <= plane.parts[part].volume / edge.parts[part].volume <= 1.1


def test_rejected_slide_is_logged(touching_heads):
    _, _, plane = touching_heads
    reasons = [j.fallback_reason for j in plane.junctions if j.mode == "edge"]
    assert any("volume by" in r or "smallest cross-section" in r for r in reasons), reasons


# ---- F-3: every reachable fallback reason ---------------------------------------------

def _edge_reasons(result):
    return [j.fallback_reason for j in result.junctions if j.mode == "edge"]


def test_fallback_no_faces_near_the_loop():
    from neuromesh.partition.synthetic import make_synthetic_neuron

    r = partition_mesh(make_synthetic_neuron().mesh, cut_mode="plane", plane_band=0.3)
    assert r.checks.ok
    assert all(j.mode == "edge" for j in r.junctions)
    assert all("no faces near the loop" in j.fallback_reason for j in r.junctions)


def test_spine_near_soma_variant_cuts_its_spine_at_the_neck():
    """Round 1 asserted a cap-area rejection here; that was the guard refusing the
    neck (its reference was the flared edge loop, F-5).  Now the neck is cut."""
    from neuromesh.partition.synthetic import make_synthetic_neuron

    syn = make_synthetic_neuron(spine_positions=((+1, 5.3, 0.0), (+1, 11.0, 0.0)))
    r = partition_mesh(syn.mesh, cut_mode="plane")
    assert r.checks.ok
    spines = [p.id for p in r.parts if p.label == "spine"]
    att = [j for j in r.junctions if j.parts[1] in spines and j.kind == "attachment"]
    assert att and all(j.mode == "plane" for j in att)
    assert any(abs(j.equivalent_radius - syn.spines[1].neck_radius) < 0.01 for j in att)


def test_fallback_cap_area_drop_after_a_larger_section():
    """The cap-area guard: an offset whose section is under 1/4 of a section found
    at an earlier offset is rejected.  Forced by trying the head (+1.5, refused by
    the volume limit) before the neck (+0.25, 21% of the head's section)."""
    from neuromesh.partition.cut import MeshState
    from neuromesh.partition.pipeline import _closed_part_volumes
    from neuromesh.partition.plane import PlaneCutRejected, plane_cut
    from neuromesh.partition.synthetic import make_synthetic_neuron

    syn = make_synthetic_neuron(spine_positions=((+1, 5.3, 0.0), (+1, 11.0, 0.0)))
    r = partition_mesh(syn.mesh, cut_mode="edge")
    j = next(j for j in r.junctions if r.parts[j.parts[1]].label == "spine")
    st = MeshState(np.asarray(syn.mesh.vertices), np.asarray(syn.mesh.faces), r.face_parts)

    class Spec:
        def __init__(self, jj):
            self.parent, self.child, self.vertices = jj.parts[0], jj.parts[1], jj.loop_vertices

    vol = _closed_part_volumes(st, [Spec(x) for x in r.junctions], len(r.parts))
    with pytest.raises(PlaneCutRejected) as exc:
        plane_cut(st, j.parts[0], j.parts[1], j.loop_vertices, part_volumes=dict(vol),
                  reference_volumes=dict(vol), offsets=(1.5, 0.25))
    assert "volume by" in str(exc.value)
    assert "of the smallest cross-section at an earlier offset" in str(exc.value)
    # the neck alone is accepted
    res = plane_cut(st, j.parts[0], j.parts[1], j.loop_vertices, part_volumes=dict(vol),
                    reference_volumes=dict(vol), offsets=(0.25,))
    assert res.faces_split > 0


def test_fallback_handle_spine_has_no_separating_loop():
    from neuromesh.partition.synthetic import make_synthetic_neuron

    r = partition_mesh(make_synthetic_neuron(spine_positions=((+1, 11.0, 0.0),),
                                             handle_spines=((+1, 16.0, 90.0),)).mesh, cut_mode="plane")
    assert r.checks.ok
    reasons = _edge_reasons(r)
    assert any("not a closed loop near the cut" in x for x in reasons), reasons
    assert any("no cross-section loop separates" in x for x in reasons), reasons


@pytest.fixture(scope="module")
def dendrite_junction():
    """Edge-mode partition of the default synthetic and its soma->dendrite... junction 2
    (dendrite -> dendrite piece), where a plane cut succeeds untouched."""
    from neuromesh.partition.synthetic import make_synthetic_neuron

    syn = make_synthetic_neuron()
    r = partition_mesh(syn.mesh, cut_mode="edge")
    return np.asarray(syn.mesh.vertices), np.asarray(syn.mesh.faces), r


def _cut(dendrite_junction, relabel=None, **kw):
    from neuromesh.partition.cut import MeshState
    from neuromesh.partition.plane import plane_cut

    V, F, r = dendrite_junction
    j = r.junctions[2]
    st = MeshState(V, F, r.face_parts)
    for f, lab in (relabel or {}).items():
        st.labels[f] = lab
    return plane_cut(st, j.parts[0], j.parts[1], j.loop_vertices, **kw), st, j


def _faces_next_to_the_cut(dendrite_junction):
    """Faces of each side that touch a face the untouched cut splits."""
    V, F, r = dendrite_junction
    _, st, j = _cut(dendrite_junction)
    split = np.flatnonzero(np.bincount(st.origin, minlength=len(F)) > 1)
    on = np.zeros(len(V), dtype=bool)
    on[F[split]] = True
    nxt = np.flatnonzero(on[F].any(axis=1) & ~np.isin(np.arange(len(F)), split))
    L = r.face_parts
    return j, [f for f in nxt if L[f] == j.parts[0]], [f for f in nxt if L[f] == j.parts[1]]


def test_untouched_dendrite_junction_cuts_flat(dendrite_junction):
    res, _, _ = _cut(dendrite_junction)
    assert res.faces_split > 0


def test_fallback_cut_would_reach_another_part(dendrite_junction):
    from neuromesh.partition.plane import PlaneCutRejected

    j, _, child_side = _faces_next_to_the_cut(dendrite_junction)
    hits = 0
    for f in child_side[:20]:
        try:
            _cut(dendrite_junction, relabel={f: 999})
        except PlaneCutRejected as exc:
            hits += "the cut would reach another part" in str(exc)
    assert hits > 0


def test_fallback_cut_would_reach_another_loop(dendrite_junction):
    from neuromesh.partition.plane import PlaneCutRejected

    j, parent_side, _ = _faces_next_to_the_cut(dendrite_junction)
    with pytest.raises(PlaneCutRejected, match="another loop between the same parts"):
        _cut(dendrite_junction, relabel={parent_side[0]: j.parts[1]})


def test_fallback_volume_check(dendrite_junction):
    from neuromesh.partition.plane import PlaneCutRejected

    _, _, r = dendrite_junction
    p, c = r.junctions[2].parts
    with pytest.raises(PlaneCutRejected, match="volume check failed"):
        _cut(dendrite_junction, part_volumes={p: 100.0, c: -1e9})
    with pytest.raises(PlaneCutRejected, match="volume by"):
        _cut(dendrite_junction, part_volumes={p: 1e9, c: 1e9}, reference_volumes={p: 1e9, c: 2e9})


def test_failed_plane_cut_falls_back_to_edge_in_the_pipeline(monkeypatch):
    """Any rejection becomes an edge cut with the reason recorded."""
    import neuromesh.partition.plane as pl
    from neuromesh.partition.plane import PlaneCutRejected
    from neuromesh.partition.synthetic import make_synthetic_neuron

    def reject(*a, **k):
        raise PlaneCutRejected("forced for the test")

    monkeypatch.setattr(pl, "plane_cut", reject)
    r = partition_mesh(make_synthetic_neuron().mesh, cut_mode="plane")
    assert r.checks.ok
    assert all(j.mode == "edge" and j.fallback_reason == "forced for the test" for j in r.junctions)
