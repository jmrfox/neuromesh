import numpy as np
import pytest
import trimesh

from neuromesh.partition.io import (
    InputMeshError,
    read_sdf,
    read_seg,
    validate_mesh,
    write_obj,
    write_sdf,
    write_seg,
)


def test_open_mesh_is_rejected():
    m = trimesh.creation.icosphere(2)
    m.update_faces(np.arange(len(m.faces)) != 0)
    with pytest.raises(InputMeshError, match="not closed"):
        validate_mesh(m)


def test_open_mesh_can_be_repaired():
    m = trimesh.creation.icosphere(2)
    m.update_faces(np.arange(len(m.faces)) != 0)
    clean, report = validate_mesh(m, repair=True)
    assert clean.is_watertight and clean.is_volume
    assert report.repaired and report.holes_filled == 1


def test_two_pieces_rejected_unless_keep_largest():
    a = trimesh.creation.icosphere(2, radius=2.0)
    b = trimesh.creation.icosphere(1).apply_translation([10, 0, 0])
    both = trimesh.util.concatenate([a, b])
    with pytest.raises(InputMeshError, match="2 connected pieces"):
        validate_mesh(both)
    clean, report = validate_mesh(both, keep_largest=True)
    assert len(clean.faces) == len(a.faces)
    assert report.components_dropped == 1


def test_inside_out_mesh_is_flipped():
    m = trimesh.creation.icosphere(2)
    m.invert()
    clean, report = validate_mesh(m)
    assert report.inverted and clean.volume > 0


def test_nonmanifold_edges_repaired():
    # Two cubes sharing one edge: that edge has four faces.
    a = trimesh.creation.box()
    b = trimesh.creation.box().apply_translation([1, 1, 0])
    both = trimesh.util.concatenate([a, b])
    with pytest.raises(InputMeshError):
        validate_mesh(both)
    clean, _ = validate_mesh(both, repair=True)
    assert clean.is_watertight and clean.is_volume


def test_sidecars_roundtrip(tmp_path):
    sdf = np.array([0.0166493, 0.5, 1.0])
    write_sdf(tmp_path / "x.sdf", sdf)
    assert (tmp_path / "x.sdf").read_text().splitlines()[:2] == ["# neuromesh-sdf v1", "faces 3"]
    assert np.allclose(read_sdf(tmp_path / "x.sdf", 3), sdf)
    seg = np.array([0, 2, 1, 1])
    write_seg(tmp_path / "x.seg", seg)
    assert np.array_equal(read_seg(tmp_path / "x.seg", 4), seg)
    with pytest.raises(ValueError, match="faces"):
        read_seg(tmp_path / "x.seg", 5)


def test_obj_coordinates_roundtrip_exactly(tmp_path):
    rng = np.random.default_rng(1)
    v = rng.normal(size=(60, 3)) * 1e3
    f = rng.permutation(60).reshape(20, 3)  # every vertex used, so none are dropped on load
    write_obj(tmp_path / "x.obj", v, f)
    back = trimesh.load(tmp_path / "x.obj", process=False)
    assert np.array_equal(np.asarray(back.vertices), v)
    assert np.array_equal(np.asarray(back.faces), f)


def test_pieces_touching_at_one_vertex_are_two_pieces():
    a = trimesh.creation.icosphere(1)
    top = a.vertices[:, 2].argmax()
    # point-reflect a through its top vertex: the copy touches a only at that vertex
    b = trimesh.Trimesh(-a.vertices + 2 * a.vertices[top], a.faces[:, ::-1], process=False)
    both = trimesh.util.concatenate([a, b])
    with pytest.raises(InputMeshError, match="2 connected pieces"):
        validate_mesh(both)
