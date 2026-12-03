"""check_output_dir must fail when a saved partition is broken (review F-3)."""

import json
import shutil

import numpy as np
import pytest

from neuromesh.partition import check_output_dir, partition_mesh
from neuromesh.partition.io import write_obj


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    from neuromesh.partition.synthetic import make_synthetic_neuron

    out = tmp_path_factory.mktemp("good")
    partition_mesh(make_synthetic_neuron().mesh, cut_mode="plane").save(out)
    assert check_output_dir(out).ok
    return out


@pytest.fixture
def copy(saved, tmp_path):
    out = tmp_path / "bad"
    shutil.copytree(saved, out)
    return out


def _parts(out):
    return json.loads((out / "parts.json").read_text())


def _junctions(out):
    return json.loads((out / "junctions.json").read_text())


def _load(out, rec):
    v, f = [], []
    for line in (out / rec["file"]).read_text().splitlines():
        if line.startswith("v "):
            v.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            f.append([int(x) - 1 for x in line.split()[1:4]])
    return np.array(v), np.array(f)


def _first_cap(out):
    """(part record, junction id, first face, count) of a spine's cap."""
    parts = _parts(out)["parts"]
    rec = next(p for p in parts if p["label"] == "spine")
    cap = rec["caps"][0]
    return rec, cap["junction"], cap["first_face"], cap["face_count"]


def _write_junctions(out, fn):
    data = _junctions(out)
    fn(data["junctions"])
    (out / "junctions.json").write_text(json.dumps(data))


def test_flipped_cap_triangles_fail(copy):
    rec, _, s, k = _first_cap(copy)
    v, f = _load(copy, rec)
    f[s : s + k] = f[s : s + k, ::-1]
    write_obj(copy / rec["file"], v, f)
    rep = check_output_dir(copy)
    assert not rep.ok and not rep.r4_shared_caps


def test_different_cap_triangles_fail(copy):
    rec, _, s, k = _first_cap(copy)
    v, f = _load(copy, rec)
    f[s : s + 2] = f[s : s + 2][::-1]  # same triangles, different order
    write_obj(copy / rec["file"], v, f)
    rep = check_output_dir(copy)
    assert not rep.ok and not rep.r4_shared_caps


def test_open_part_fails(copy):
    rec, _, s, k = _first_cap(copy)
    v, f = _load(copy, rec)
    keep = np.ones(len(f), dtype=bool)
    keep[0 if s > 0 else s + k] = False  # drop one surface face
    shifted = {c["junction"]: c for c in rec["caps"]}
    write_obj(copy / rec["file"], v, f[keep])
    # the cap now starts one face earlier
    parts = _parts(copy)
    for p in parts["parts"]:
        if p["id"] == rec["id"]:
            for c in p["caps"]:
                c["first_face"] -= 1
    (copy / "parts.json").write_text(json.dumps(parts))
    assert shifted
    rep = check_output_dir(copy)
    assert not rep.ok and not rep.r3_closed


def test_missing_attachment_fails(copy):
    _write_junctions(copy, lambda js: js.pop(next(i for i, j in enumerate(js) if j["kind"] == "attachment")))
    rep = check_output_dir(copy)
    assert not rep.ok and not rep.r7_tree


def test_x_off_a_plane_cap_fails(copy):
    def move(js):
        j = next(j for j in js if j["mode"] == "plane")
        j["point"] = (np.asarray(j["point"]) + 10.0 * j["equivalent_radius"] * np.asarray(
            _perpendicular(j["normal"]))).tolist()

    _write_junctions(copy, move)
    rep = check_output_dir(copy)
    assert not rep.ok and not rep.plane_x_on_cap


def test_x_out_of_the_cap_plane_fails(copy):
    def lift(js):
        j = next(j for j in js if j["mode"] == "plane")
        j["point"] = (np.asarray(j["point"]) + 0.5 * j["equivalent_radius"] * np.asarray(j["normal"])).tolist()

    _write_junctions(copy, lift)
    rep = check_output_dir(copy)
    assert not rep.ok and not rep.plane_x_on_cap


def test_parent_child_swapped_fails(copy):
    def swap(js):
        j = next(j for j in js if j["kind"] == "attachment")
        j["parts"] = j["parts"][::-1]

    _write_junctions(copy, swap)
    rep = check_output_dir(copy)
    assert not rep.ok and not rep.r7_tree


def _perpendicular(n):
    n = np.asarray(n, dtype=float)
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    p = np.cross(n, a)
    return p / np.linalg.norm(p)


def test_cap_boundary_must_be_one_loop():
    from neuromesh.partition.checks import _cap_boundary_is_simple

    one = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], dtype=float)
    two = np.concatenate([one, one + 5.0])  # two disjoint triangles: two boundary loops
    assert _cap_boundary_is_simple(one)
    assert not _cap_boundary_is_simple(two)
