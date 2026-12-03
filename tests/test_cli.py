"""The neuromesh-partition command line."""

import json

import pytest

from neuromesh.partition import check_output_dir
from neuromesh.partition.cli import build_parser, main
from neuromesh.partition.io import write_sdf


def test_cli_flags_match_cpp_names():
    args = build_parser().parse_args(
        "--input a.obj --output-dir out --rays 10 --cone-angle 1.5 --no-postprocess --clusters 4 "
        "--lambda 0.3 --min-faces 40 --min-spine-faces 12 --bridge-max-faces 200 "
        "--spine-sdf-percentile 70 --max-passes 5 --soma-id 3 --allow-open".split()
    )
    assert (args.rays, args.cone_angle, args.postprocess, args.clusters, args.lam) == (10, 1.5, False, 4, 0.3)
    assert (args.min_faces, args.min_spine_faces, args.bridge_max_faces) == (40, 12, 200)
    assert (args.spine_sdf_percentile, args.max_passes, args.soma_id, args.repair) == (70, 5, 3, True)
    assert args.cut_mode == "plane"


def test_cli_end_to_end(synthetic, synthetic_sdf, tmp_path):
    mesh_path = tmp_path / "neuron.obj"
    synthetic.mesh.export(mesh_path)
    sdf_path = tmp_path / "neuron.sdf"
    write_sdf(sdf_path, synthetic_sdf)
    out = tmp_path / "out"
    code = main(["--input", str(mesh_path), "--output-dir", str(out), "--sdf-file", str(sdf_path), "--quiet"])
    assert code == 0
    assert check_output_dir(out).ok
    parts = json.loads((out / "parts.json").read_text())["parts"]
    assert sorted(p["label"] for p in parts).count("spine") == len(synthetic.spines)
    junctions = json.loads((out / "junctions.json").read_text())["junctions"]
    assert {j["mode"] for j in junctions} == {"plane"}


def test_cli_rejects_open_mesh(tmp_path, capsys):
    import trimesh

    m = trimesh.creation.icosphere()
    m.update_faces(list(range(1, len(m.faces))))
    path = tmp_path / "open.obj"
    m.export(path)
    assert main(["--input", str(path), "--output-dir", str(tmp_path / "o"), "--quiet"]) == 2
    assert "error" in capsys.readouterr().err


def test_cli_seg_file_needs_sdf(synthetic, tmp_path, capsys):
    path = tmp_path / "n.obj"
    synthetic.mesh.export(path)
    seg = tmp_path / "n.seg"
    from neuromesh.partition.io import write_seg

    write_seg(seg, [0] * len(synthetic.mesh.faces))
    assert main(["--input", str(path), "--output-dir", str(tmp_path / "o"), "--seg-file", str(seg), "--quiet"]) == 2


def test_cli_missing_input_exits_2(tmp_path, capsys):
    code = main(["--input", str(tmp_path / "nope.obj"), "--output-dir", str(tmp_path / "out")])
    assert code == 2
    assert "file not found" in capsys.readouterr().err


def test_cli_unreadable_input_exits_2(tmp_path, capsys):
    bad = tmp_path / "bad.obj"
    bad.write_bytes(b"\x00\x01 not a mesh \xff")
    code = main(["--input", str(bad), "--output-dir", str(tmp_path / "out")])
    assert code == 2
    assert "error:" in capsys.readouterr().err


def test_load_mesh_missing_raises_input_mesh_error(tmp_path):
    from neuromesh.partition import InputMeshError, load_mesh

    with pytest.raises(InputMeshError):
        load_mesh(tmp_path / "nope.obj")


def test_no_postprocess_help_has_no_misleading_default():
    text = " ".join(build_parser().format_help().split())
    assert "default: True" not in text  # store_false flags (e.g. --no-postprocess) would show it
    assert "(default: keep them) (default" not in text


def test_cli_bad_fov_box_exits_2(tmp_path, capsys):
    code = main(["--input", str(tmp_path / "x.obj"), "--output-dir", str(tmp_path / "out"), "--fov-box", "1,2,3"])
    assert code == 2
    assert "--fov-box" in capsys.readouterr().err


def test_cli_negative_fov_margin_exits_2(tmp_path, capsys):
    code = main(["--input", str(tmp_path / "x.obj"), "--output-dir", str(tmp_path / "out"),
                 "--fov-box", "auto", "--fov-margin", "-1"])
    assert code == 2
    assert "--fov-margin" in capsys.readouterr().err
