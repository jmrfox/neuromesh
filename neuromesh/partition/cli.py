"""``neuromesh-partition``: partition a closed neuron mesh into labelled closed parts.

Flags follow neuromesh-cgal's ``mesh_segmentation`` and ``mesh_partition``
(same names and defaults), plus ``--cut-mode`` and the options new here.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from . import merge as M
from . import points as PT
from .io import InputMeshError, load_mesh, read_sdf, read_seg, write_sdf
from .pipeline import DEFAULT_MAX_SMOOTHING_WINDOW, partition_mesh
from .sdf import DEFAULT_CONE_ANGLE, DEFAULT_RAYS
from .segment import DEFAULT_CLUSTERS, DEFAULT_LAMBDA


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="neuromesh-partition",
        description="Partition a closed, single-piece neuron surface mesh into closed soma / dendrite / "
        "spine parts and write the junction (cut) records that join them.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    io = p.add_argument_group("input and output")
    io.add_argument("--input", required=True, help="input mesh (OBJ, PLY, STL, anything trimesh reads)")
    io.add_argument("--output-dir", required=True, help="directory for parts/, parts.json, junctions.json, ...")
    io.add_argument("--cut-mode", choices=["plane", "edge"], default="plane",
                    help="flat cuts (fall back to edge per junction) or cuts along mesh edges")
    io.add_argument("--repair", action="store_true",
                    help="repair open / non-manifold input (drop bad faces, keep the largest piece, fill holes)")
    io.add_argument("--allow-open", dest="repair", action="store_true",
                    help="same as --repair (the C++ flag; open input cannot be partitioned as is)")
    io.add_argument("--keep-largest", action="store_true", help="keep only the largest connected piece")
    io.add_argument("--write-sdf", action="store_true", help="also write the SDF sidecar (sdf.sdf) for reuse")
    io.add_argument("--quiet", action="store_true", help="no progress output")

    sdf = p.add_argument_group("SDF (mesh_segmentation --sdf)")
    sdf.add_argument("--rays", type=int, default=DEFAULT_RAYS, help="rays cast per face")
    sdf.add_argument("--cone-angle", type=float, default=DEFAULT_CONE_ANGLE, help="ray cone angle in radians")
    sdf.add_argument("--no-postprocess", dest="postprocess", action="store_false",
                     help="disable SDF post-processing (filling, bilateral smoothing, normalization), "
                     "which is on unless this flag is given%(default).0s")
    sdf.add_argument("--smoothing-window", type=int, default=None,
                     help="bilateral window in face rings (default: CGAL's sqrt(faces/2000)+1, "
                     "capped at --max-smoothing-window)")
    sdf.add_argument("--max-smoothing-window", type=int, default=DEFAULT_MAX_SMOOTHING_WINDOW)
    sdf.add_argument("--sdf-file", help="read SDF values from this sidecar instead of computing them")

    seg = p.add_argument_group("segmentation (mesh_segmentation --segment)")
    seg.add_argument("--clusters", type=int, default=DEFAULT_CLUSTERS, help="soft-cluster count")
    seg.add_argument("--lambda", dest="lam", type=float, default=DEFAULT_LAMBDA, help="graph-cut smoothness")
    seg.add_argument("--seed", type=int, default=0, help="random seed for the mixture fit")
    seg.add_argument("--seg-file", help="read graph-cut segment ids from this sidecar instead of segmenting")

    mg = p.add_argument_group("merge and labels (mesh_segmentation --merge)")
    mg.add_argument("--min-faces", type=int, default=M.DEFAULT_MIN_FACES, help="artifact merge threshold")
    mg.add_argument("--min-spine-faces", type=int, default=M.DEFAULT_MIN_SPINE_FACES,
                    help="minimum faces of a spine")
    mg.add_argument("--bridge-max-faces", type=int, default=M.DEFAULT_BRIDGE_MAX_FACES,
                    help="bridge/neck merge threshold")
    mg.add_argument("--spine-sdf-percentile", type=float, default=M.DEFAULT_SPINE_SDF_PERCENTILE,
                    help="a spine is thinner than this percentile of part median SDFs")
    mg.add_argument("--max-passes", type=int, default=M.DEFAULT_MAX_PASSES, help="merge iteration limit")
    mg.add_argument("--soma-id", type=int, default=None, help="soma segment id (default: detect)")
    mg.add_argument("--soma-rule", choices=["thick_area", "faces"], default="thick_area",
                    help="soma detection: largest area x median SDF, or the C++ largest-face-count rule")
    mg.add_argument("--spine-max-area-fraction", type=float, default=M.DEFAULT_SPINE_MAX_AREA_FRACTION,
                    help="a spine has at most this fraction of the cell's surface area")
    mg.add_argument("--spine-max-faces", type=int, default=None, help="optional face-count cap for spines")
    mg.add_argument("--spine-max-length", type=float, default=1.5,
                    help="longest spine, as its extent along its principal axis in soma radii "
                    "(sqrt(soma area / 4 pi)); longer thin parts are dendrite. 0 turns the limit off")
    mg.add_argument("--spine-min-area-fraction", type=float, default=M.DEFAULT_SPINE_MIN_AREA_FRACTION,
                    help="D-16: a spine smaller than this fraction of the cell's surface joins the soma or "
                    "dendrite it attaches to; 0 turns this off")
    mg.add_argument("--fov-box", default=None, metavar="auto|x0,y0,z0,x1,y1,z1",
                    help="field-of-view box (D-20; off by default): a spine that reaches it and has no neck "
                         "(a rim piece of a dendrite's flat cut end) joins its dendrite; auto = mesh bounding box")
    mg.add_argument("--fov-margin", type=float, default=M.DEFAULT_FOV_MARGIN,
                    help="how near the FOV box counts as reaching it, as a fraction of its largest side")
    mg.add_argument("--spine-neck-ratio", type=float, default=M.DEFAULT_SPINE_NECK_RATIO,
                    help="D-30: a spine starts at its neck. When the narrowest ring round a spine (before its "
                    "head) is at most this fraction of the ring where it meets its parent, the wide base "
                    "goes to the parent; 0 turns this off")
    mg.add_argument("--label-rule", choices=list(M.LABEL_RULES), default="structure",
                    help="structure: dendrites are big processes and the path to them, every other connected "
                    "group of parts is one spine (D-15); sdf: the thinness-percentile rule of PR #1")
    mg.add_argument("--keep-dents", dest="merge_dents", action="store_false",
                    help="keep leaf parts that are flat or concave patches (non-positive closed volume) "
                    "instead of merging them into their neighbour (merging is the default); such parts fail R3%(default).0s")
    mg.add_argument("--leaf-stub-into-soma", action="store_true",
                    help="C++ behaviour: merge small thick leaves into the soma (default: keep them)%(default).0s")

    mg.add_argument("--no-tunnels-to-spines", dest="tunnels_to_spines", action="store_false",
                    help="leave tunnels in soma/dendrite parts where they are (by default each one goes into "
                         "the spine it touches, or a new spine part named 'spine H<n>', D-34)%(default).0s")

    pt = p.add_argument_group("point guidance (D-21)")
    pt.add_argument("--points", metavar="CSV",
                    help="labelled points (columns object_name, x_px, y_px, z_slice) that decide the parts: "
                    "each point within --points-max-distance of the surface ends up on a part of its section "
                    "(soma, Dendrite N, TS N)")
    pt.add_argument("--points-z-scale", type=float, default=PT.DEFAULT_Z_SCALE,
                    help="mesh z = slice index x this (slice spacing over pixel size); x and y are used as given")
    pt.add_argument("--points-pixel-nm", type=float, default=PT.DEFAULT_PIXEL_NM,
                    help="size of one mesh unit in nm (for reporting distances only)")
    pt.add_argument("--points-max-distance", type=float, default=PT.DEFAULT_MAX_DISTANCE,
                    help="points farther than this from the surface (mesh units) are outliers and ignored")
    pt.add_argument("--points-tie-distance", type=float, default=PT.DEFAULT_TIE_DISTANCE,
                    help="a point may seed its own section's main piece instead of its nearest surface if that "
                    "piece is at most this much farther (mesh units; default half a slice)")
    pt.add_argument("--points-beta", type=float, default=PT.DEFAULT_BETA,
                    help="how strongly concave creases block the spread of labels")
    pt.add_argument("--points-gamma", type=float, default=PT.DEFAULT_GAMMA,
                    help="how strongly changes in thickness (log SDF) block the spread of labels")
    pt.add_argument("--points-cv", type=int, default=0, metavar="FOLDS",
                    help="also report how well hidden points are predicted from the others (k-fold "
                    "cross-validation; 0 = off)")

    ct = p.add_argument_group("cuts")
    ct.add_argument("--plane-band", type=float, default=2.0,
                    help="plane cuts may move the boundary within this many loop radii")
    ct.add_argument("--no-cap-check", dest="check_caps", action="store_false",
                    help="skip counting cap diagonals that pass through the surface (counted by default)%(default).0s")
    return p


def _partition(args, mesh, sdf, segments, fov_box, points):
    return partition_mesh(
        mesh, cut_mode=args.cut_mode, sdf=sdf, segments=segments, source=args.input, verbose=not args.quiet,
        points=points,
        rays=args.rays, cone_angle=args.cone_angle, postprocess=args.postprocess,
        smoothing_window=args.smoothing_window, max_smoothing_window=args.max_smoothing_window,
        clusters=args.clusters, lam=args.lam, seed=args.seed,
        min_faces=args.min_faces, min_spine_faces=args.min_spine_faces, bridge_max_faces=args.bridge_max_faces,
        spine_sdf_percentile=args.spine_sdf_percentile, max_passes=args.max_passes, soma_id=args.soma_id,
        soma_rule=args.soma_rule, spine_max_area_fraction=args.spine_max_area_fraction,
        spine_max_faces=args.spine_max_faces,
        spine_max_length=args.spine_max_length or None,
        spine_min_area_fraction=args.spine_min_area_fraction, label_rule=args.label_rule,
        leaf_stub_into_soma=args.leaf_stub_into_soma,
        fov_box=fov_box, fov_margin=args.fov_margin, spine_neck_ratio=args.spine_neck_ratio,
        merge_dents=args.merge_dents,
        tunnels_to_spines=args.tunnels_to_spines,
        plane_band=args.plane_band, check_caps=args.check_caps,
        point_max_distance=args.points_max_distance, point_tie_distance=args.points_tie_distance,
        point_beta=args.points_beta,
        point_gamma=args.points_gamma, point_pixel_nm=args.points_pixel_nm,
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    log = (lambda *a: None) if args.quiet else (lambda *a: print("[neuromesh]", *a, flush=True))
    t0 = time.perf_counter()
    if not args.fov_margin >= 0:  # (also rejects nan)
        print(f"error: --fov-margin must be >= 0, got {args.fov_margin}", file=sys.stderr)
        return 2
    if not 0 <= args.spine_neck_ratio < 1:  # (also rejects nan)
        print(f"error: --spine-neck-ratio must be at least 0 (0 = off) and below 1, got {args.spine_neck_ratio}",
              file=sys.stderr)
        return 2
    fov_box = args.fov_box
    if fov_box is not None and fov_box != "auto":
        try:
            fov_box = tuple(float(x) for x in fov_box.split(","))
            if len(fov_box) != 6:
                raise ValueError("need 6 numbers")
        except ValueError:
            print("error: --fov-box takes auto or x0,y0,z0,x1,y1,z1", file=sys.stderr)
            return 2
    try:
        mesh, report = load_mesh(args.input, repair=args.repair, keep_largest=args.keep_largest)
    except InputMeshError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if fov_box is not None:
        try:
            M.resolve_fov_box(np.asarray(mesh.vertices, dtype=np.float64), fov_box, args.fov_margin)
        except M.FovBoxError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    log(f"loaded {args.input}: {report.faces} faces"
        + (f" (repaired: {report.holes_filled} holes filled, {report.faces_dropped} faces dropped)"
           if report.repaired else ""))
    points = None
    if args.points:
        try:
            points = PT.read_points(args.points, z_scale=args.points_z_scale)
        except (OSError, PT.PointsError, ValueError, KeyError) as exc:
            print(f"error: cannot read points: {exc}", file=sys.stderr)
            return 2
        log(f"read {len(points)} points in {len(set(points.sections))} sections from {args.points}")
    sdf = read_sdf(args.sdf_file, len(mesh.faces)) if args.sdf_file else None
    segments = read_seg(args.seg_file, len(mesh.faces)) if args.seg_file else None
    if sdf is None and segments is not None:
        print("error: --seg-file needs --sdf-file (merging uses SDF values)", file=sys.stderr)
        return 2
    try:
        result = _partition(args, mesh, sdf, segments, fov_box, points)
    except PT.PointsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    result.input_report = report
    if points is not None and args.points_cv > 0:
        from .io import validate_mesh
        from .topology import twin_halfedges

        clean, _ = validate_mesh(mesh, repair=args.repair, keep_largest=args.keep_largest)  # as the run saw it
        v = np.asarray(clean.vertices, dtype=np.float64)
        f = np.asarray(clean.faces, dtype=np.int64)
        acc, conf = PT.holdout_accuracy(
            v, f, twin_halfedges(f, len(v)), result.sdf, points, folds=args.points_cv,
            max_distance=args.points_max_distance, tie_distance=args.points_tie_distance,
            beta=args.points_beta, gamma=args.points_gamma, min_piece_faces=args.min_faces)
        result.log["points_cv"] = f"{args.points_cv}-fold held-out accuracy {acc:.3f}"
        result.log["points_cv_confusions"] = {f"{a} -> {b}": n for (a, b), n in
                                              sorted(conf.items(), key=lambda kv: -kv[1])}
        log(f"points: {args.points_cv}-fold held-out accuracy {acc:.3f}")
    out = result.save(args.output_dir)
    if args.write_sdf:
        write_sdf(Path(out) / "sdf.sdf", result.sdf)
    kinds = {k: sum(p.label == k for p in result.parts) for k in ("soma", "dendrite", "spine")}
    att = sum(j.kind == "attachment" for j in result.junctions)
    planes = sum(j.mode == "plane" for j in result.junctions)
    log(f"{len(result.parts)} parts (soma {kinds['soma']}, dendrite {kinds['dendrite']}, spine {kinds['spine']}); "
        f"{att} attachment + {len(result.junctions) - att} contact junctions, {planes} plane cuts; "
        f"checks {'PASS' if result.checks.ok else 'FAIL'}; {time.perf_counter() - t0:.0f} s -> {out}")
    if not result.checks.ok:
        for f in result.checks.failures:
            print(f"check failed: {f}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
