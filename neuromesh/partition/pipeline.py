"""``partition_mesh``: SDF -> segment -> merge + label [-> point guidance] -> cut + cap."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import trimesh

from . import merge as M
from .checks import CheckReport, check_partition, signed_volume
from .cut import Junction, MeshState, assemble_parts, count_cap_surface_hits, make_cap
from .io import InputReport, validate_mesh, write_obj, write_seg
from . import points as PT
from . import tunnels as TN
from .sdf import DEFAULT_CONE_ANGLE, DEFAULT_RAYS, compute_sdf, default_window
from .segment import DEFAULT_CLUSTERS, DEFAULT_LAMBDA, segment_from_sdf
from .topology import twin_halfedges

CUT_MODES = ("plane", "edge")
DEFAULT_MAX_SMOOTHING_WINDOW = 10


@dataclass
class PartitionOptions:
    """All tunable parameters (C++ defaults where the C++ has them)."""

    cut_mode: str = "plane"
    # input (R1)
    repair: bool = False
    keep_largest: bool = False
    # SDF
    rays: int = DEFAULT_RAYS
    cone_angle: float = DEFAULT_CONE_ANGLE
    postprocess: bool = True
    smoothing_window: int | None = None  # None: CGAL's sqrt(faces/2000)+1, capped
    max_smoothing_window: int = DEFAULT_MAX_SMOOTHING_WINDOW
    ray_engine: str = "auto"
    # segment
    clusters: int = DEFAULT_CLUSTERS
    lam: float = DEFAULT_LAMBDA
    seed: int = 0
    # merge + label
    min_faces: int = M.DEFAULT_MIN_FACES
    min_spine_faces: int = M.DEFAULT_MIN_SPINE_FACES
    bridge_max_faces: int = M.DEFAULT_BRIDGE_MAX_FACES
    spine_sdf_percentile: float = M.DEFAULT_SPINE_SDF_PERCENTILE
    max_passes: int = M.DEFAULT_MAX_PASSES
    soma_id: int | None = None  # segment id after the graph cut, as the C++ --soma-id
    spine_max_faces: int | None = None
    spine_max_area_fraction: float = M.DEFAULT_SPINE_MAX_AREA_FRACTION
    spine_max_length: float | None = M.DEFAULT_SPINE_MAX_LENGTH_SOMA_RADII  # in soma radii; None or <= 0 = no limit
    spine_min_area_fraction: float = M.DEFAULT_SPINE_MIN_AREA_FRACTION  # D-16: smaller spines join their parent
    label_rule: str = "structure"  # D-15 ("structure") or PR #1's thinness rule ("sdf")
    fov_box: str | tuple | None = None  # D-20: "auto" (mesh bounding box) or (x0, y0, z0, x1, y1, z1); None = off
    fov_margin: float = M.DEFAULT_FOV_MARGIN  # of the box's largest side
    spine_neck_ratio: float = M.DEFAULT_SPINE_NECK_RATIO  # D-30: a spine starts at its neck; 0 = off
    soma_rule: str = "thick_area"  # or "faces" (C++: largest segment by face count)
    merge_dents: bool = True  # a leaf with non-positive closed volume (flat/concave patch) joins its neighbour
    leaf_stub_into_soma: bool = False  # C++ merges small thick leaves into the soma (D-10: keep them)
    # plane cut
    plane_band: float = 2.0  # search radius around the loop, in loop radii
    check_caps: bool = True
    # point guidance (D-21; only with ``points``)
    point_max_distance: float = PT.DEFAULT_MAX_DISTANCE  # mesh units; farther points are outliers
    point_tie_distance: float = PT.DEFAULT_TIE_DISTANCE  # a point's own section may be this much farther than the nearest surface
    point_beta: float = PT.DEFAULT_BETA  # random walker: crease weight
    point_gamma: float = PT.DEFAULT_GAMMA  # random walker: thickness-jump weight
    point_pixel_nm: float = PT.DEFAULT_PIXEL_NM  # mesh unit in nm, for reporting distances only
    # D-34: every tunnel in a soma/dendrite part goes into a spine (an existing one, or a new "spine H<n>")
    tunnels_to_spines: bool = True

    def merge_options(self) -> M.MergeOptions:
        return M.MergeOptions(
            min_faces=self.min_faces,
            min_spine_faces=self.min_spine_faces,
            bridge_max_faces=self.bridge_max_faces,
            spine_sdf_percentile=self.spine_sdf_percentile,
            soma_id=self.soma_id,
            max_passes=self.max_passes,
            soma_rule=self.soma_rule,
            leaf_stub_into_soma=self.leaf_stub_into_soma,
        )

    def kind_rule(self) -> M.KindRule:
        return M.KindRule(
            spine_sdf_percentile=self.spine_sdf_percentile,
            min_spine_faces=self.min_spine_faces,
            spine_max_area_fraction=self.spine_max_area_fraction,
            spine_max_faces=self.spine_max_faces,
            spine_max_length_soma_radii=self.spine_max_length,
            spine_min_area_fraction=self.spine_min_area_fraction,
            label_rule=self.label_rule,
            fov_box=self.fov_box,
            fov_margin=self.fov_margin,
            spine_neck_ratio=self.spine_neck_ratio,
        )

    def kind_rule_without_neck(self) -> M.KindRule:
        """The same rule with D-30 off: for the clean-up passes whose neck decisions would not be kept
        (the points-free shape pass when points are given, and D-34's rebuild)."""
        return replace(self, spine_neck_ratio=0.0).kind_rule()


@dataclass
class Part:
    id: int
    label: str  # soma / dendrite / spine
    mesh: trimesh.Trimesh
    surface_faces: int  # faces taken from the input surface (caps excluded)
    volume: float
    area: float
    mean_sdf: float
    caps: dict[int, tuple[int, int]]  # junction id -> (first face, count) in mesh.faces
    section: str | None = None  # D-21: annotated section ("soma", "dendrite 3", "spine TS28"), None if none
    # D-28 (runs with points only): a part holds a used point; a spine without one is named "spine NP<n>"
    has_points: bool | None = None
    face_sdf: np.ndarray | None = None  # SDF of each surface face (mesh.faces[:surface_faces]), for the viewer
    tunnels_from: list[dict] | None = None  # D-34: patches with a tunnel this spine took from a soma/dendrite part
    neck_moved: dict | None = None  # D-30: {ratio, share_moved} when this spine's base went to its parent

    @property
    def filename(self) -> str:
        return f"part_{self.id:03d}_{self.label}.obj"


@dataclass
class PartitionResult:
    parts: list[Part]
    junctions: list[Junction]
    face_parts: np.ndarray  # part id per input face
    sdf: np.ndarray  # per input face
    segments: np.ndarray  # graph-cut segment id per input face
    options: PartitionOptions
    input_report: InputReport
    input_volume: float
    checks: CheckReport | None = None
    log: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    mixed_part_warnings: list[dict] = field(default_factory=list)  # D-13, see neuromesh.partition.mixed
    tunnels_moved: list[str] = field(default_factory=list)  # D-16 merges that put a tunnel in a soma/dendrite part
    point_records: list[dict] | None = None  # D-21: one record per annotated point (points.json)
    tunnel_lines: list[str] = field(default_factory=list)  # D-34: one line per tunnel in a soma/dendrite part

    def run_checks(self) -> CheckReport:
        self.checks = check_partition(
            [(p.mesh.vertices, p.mesh.faces) for p in self.parts],
            [p.caps for p in self.parts],
            [j.to_record() for j in self.junctions],
            self.input_volume,
            labels=[p.label for p in self.parts],
            sections=([p.section if p.has_points else None for p in self.parts]
                      if self.point_records is not None else None),  # D-28: NP spines are not annotated
        )
        if self.point_records is not None:
            bad = [r for r in self.point_records if r["used"] and not r["agrees"] and not r["unresolved"]]
            if bad:
                self.checks.points_agree = False
                self.checks.failures += [
                    f"D-21 point {r['row']} ({r['object_name']}): on part {r['part']} "
                    f"({r['part_section']}), not {r['section']}" for r in bad]
        if self.tunnels_moved:
            self.checks.no_tunnel_moved = False
            self.checks.failures += self.tunnels_moved
        self.checks.warnings = [_warning_text(w) for w in self.mixed_part_warnings]
        if self.point_records is not None:
            self.checks.warnings += [
                f"D-21 point {r['row']} ({r['object_name']}) unresolved: {r['unresolved']}"
                for r in self.point_records if r["used"] and r["unresolved"] and not r["agrees"]]
        return self.checks

    def save(self, out_dir: str | os.PathLike) -> Path:
        out = Path(out_dir)
        (out / "parts").mkdir(parents=True, exist_ok=True)
        for old in (out / "parts").glob("part_*.obj"):
            old.unlink()
        records = []
        for p in self.parts:
            write_obj(out / "parts" / p.filename, p.mesh.vertices, p.mesh.faces,
                      header=f"neuromesh part {p.id} ({p.label})")
            rec = {
                "id": p.id,
                "label": p.label,
                "faces": int(p.surface_faces),
                "volume": float(p.volume),
                "area": float(p.area),
                "mean_sdf": float(p.mean_sdf),
                "section": p.section,
                **({} if p.has_points is None else {"has_points": p.has_points}),
                "file": f"parts/{p.filename}",
                "caps": [
                    {"junction": int(j), "first_face": int(s), "face_count": int(k)}
                    for j, (s, k) in sorted(p.caps.items())
                ],
            }
            if p.tunnels_from:
                rec["tunnels_from"] = p.tunnels_from
            if p.neck_moved:
                rec["neck_moved"] = p.neck_moved
            records.append(rec)
        (out / "parts.json").write_text(
            json.dumps({"input_volume": float(self.input_volume), "parts": records}, indent=2)
        )
        (out / "junctions.json").write_text(
            json.dumps({"junctions": [j.to_record() for j in self.junctions]}, indent=2)
        )
        write_seg(out / "segment.seg", self.face_parts)
        fs = out / "face_sdf.npz"
        if all(p.face_sdf is not None for p in self.parts):
            # one float32 per surface face of every part, parts in parts.json order (the viewer's thickness colours)
            np.savez_compressed(fs, surface=np.concatenate([p.face_sdf for p in self.parts]).astype(np.float32))
        elif fs.exists():
            fs.unlink()
        pj = out / "points.json"
        if self.point_records is not None:
            pj.write_text(json.dumps({"points": self.point_records}, indent=1))
        elif pj.exists():
            pj.unlink()
        (out / "partition_log.txt").write_text(self.log_text())
        return out

    def log_text(self) -> str:
        o = self.options
        lines = ["# neuromesh-partition (python) v1"]
        ir = self.input_report
        lines += [
            f"input {ir.source}",
            f"input_faces {ir.faces}",
            f"input_vertices {ir.vertices}",
            f"input_volume {self.input_volume:.10g}",
            f"input_repaired {int(ir.repaired)} components_dropped {ir.components_dropped} "
            f"faces_dropped {ir.faces_dropped} holes_filled {ir.holes_filled} inverted {int(ir.inverted)}",
            f"cut_mode {o.cut_mode}",
        ]
        for k, v in sorted(asdict(o).items()):
            lines.append(f"option {k} {v}")
        for k, v in self.log.items():
            lines.append(f"{k} {v}")
            if k == "tunnels_to_spines":
                lines += [f"  {x}" for x in self.tunnel_lines]
        modes = [j.mode for j in self.junctions]
        lines.append(f"junctions {len(self.junctions)} plane {modes.count('plane')} edge {modes.count('edge')}")
        fb = [j for j in self.junctions if j.fallback_reason]
        lines.append(f"plane_fallbacks {len(fb)}")
        for j in fb:
            lines.append(f"  fallback junction {j.id} parts {j.parts[0]}-{j.parts[1]}: {j.fallback_reason}")
        lines.append(f"fan_caps {sum(j.triangulation == 'fan' for j in self.junctions)}")
        lines.append(f"cap_surface_hits {sum(j.cap_surface_hits for j in self.junctions)}")
        for k, v in self.timings.items():
            lines.append(f"time_{k}_s {v:.2f}")
        if self.checks is not None:
            lines.append(f"checks {'PASS' if self.checks.ok else 'FAIL'}: {self.checks.summary()}")
            lines += [f"  {f}" for f in self.checks.failures]
        lines.append(f"mixed_part_warnings {len(self.mixed_part_warnings)} (possible mixed parts; not failures)")
        lines += [f"  {_warning_text(w)}" for w in self.mixed_part_warnings]
        lines.append("")
        lines.append("# part label faces volume")
        for p in self.parts:
            lines.append(f"{p.id} {p.label} {p.surface_faces} {p.volume:.6g}")
        return "\n".join(lines) + "\n"


def partition_mesh(
    mesh: trimesh.Trimesh,
    cut_mode: str = "plane",
    *,
    sdf: np.ndarray | None = None,
    segments: np.ndarray | None = None,
    source: str = "<mesh>",
    verbose: bool = False,
    points: PT.AnnotatedPoints | None = None,
    **options,
) -> PartitionResult:
    """Partition a closed, single-piece neuron surface into labelled closed parts.

    ``sdf`` / ``segments`` may be given (per face of the validated mesh) to skip
    those stages, e.g. from C++ ``.sdf``/``.seg`` sidecars.  ``points`` (D-21):
    labelled points (see ``neuromesh.partition.points``) that decide the parts:
    every point within ``point_max_distance`` of the surface ends up on a part of
    its own section.  Other keyword arguments are ``PartitionOptions`` fields.
    """
    if cut_mode not in CUT_MODES:
        raise ValueError(f"cut_mode must be one of {CUT_MODES}, got {cut_mode!r}")
    opts = PartitionOptions(cut_mode=cut_mode, **options)
    timings: dict[str, float] = {}
    log: dict = {}

    def stage(name):
        t = time.perf_counter()

        def done():
            timings[name] = time.perf_counter() - t
            if verbose:
                print(f"[neuromesh] {name}: {timings[name]:.1f} s")

        return done

    done = stage("load")
    clean, report = validate_mesh(mesh, repair=opts.repair, keep_largest=opts.keep_largest, source=source)
    vertices = np.asarray(clean.vertices, dtype=np.float64)
    faces = np.asarray(clean.faces, dtype=np.int64)
    input_volume = signed_volume(vertices, faces)
    twin = twin_halfedges(faces, len(vertices))
    done()

    done = stage("sdf")
    if sdf is None:
        window = opts.smoothing_window
        if window is None:
            window = min(default_window(len(faces)), opts.max_smoothing_window)
        res = compute_sdf(clean, rays=opts.rays, cone_angle=opts.cone_angle, postprocess=opts.postprocess,
                          smoothing_window=window, engine=opts.ray_engine)
        sdf_values = res.values
        log.update(sdf_engine=res.engine, sdf_window=res.window, sdf_missing=res.missing,
                   sdf_raw_min=f"{res.raw_min:.6g}", sdf_raw_max=f"{res.raw_max:.6g}")
    else:
        sdf_values = np.asarray(sdf, dtype=np.float64)
        if len(sdf_values) != len(faces):
            raise ValueError("sdf has the wrong length for this mesh")
        log.update(sdf_source="given")
    done()

    done = stage("segment")
    if segments is None:
        seg = segment_from_sdf(vertices, faces, sdf_values, clusters=opts.clusters, lam=opts.lam,
                               seed=opts.seed, twin=twin)
        segs = seg.segments
        log.update(segments=seg.n_segments, gmm_means=np.round(seg.gmm_means, 4).tolist())
    else:
        segs = np.asarray(segments, dtype=np.int64)
        log.update(segments=len(np.unique(segs)), segments_source="given")
    done()

    done = stage("merge")
    areas = _face_areas(vertices, faces)
    mr = M.merge_segments(segs, sdf_values, twin, opts.merge_options(), face_areas=areas)
    log.update(merged_segments=mr.segments_after, merge_operations=len(mr.merges),
               merge_rules=dict(_count(r.rule for r in mr.merges)),
               soma_segment=mr.soma_segment, merge_spine_sdf_threshold=f"{mr.spine_sdf_threshold:.6g}")
    # D-30 with points: only the guided pass decides (its cases are the ones logged), so the shape
    # pass leaves every spine whole, and the seeds of spines without points keep their plates
    shape_rule = opts.kind_rule() if points is None else opts.kind_rule_without_neck()
    tree = M.build_part_graph(vertices, faces, twin, mr.labels, mr.soma_segment, sdf_values, areas,
                              rule=shape_rule, min_faces=opts.min_faces, merge_dents=opts.merge_dents)
    reg = tree.report
    log.update(
        regularize_faces_moved=reg.faces_moved,
        regularize_pinches=reg.pinches_fixed,
        regularize_triple_fixes=reg.triple_fixes,
        regularize_spines_relabelled_dendrite=reg.spines_relabelled_dendrite,
        regularize_dendrites_relabelled_spine=reg.dendrites_relabelled_spine,
        regularize_merges=len(reg.merges),
        regularize_merge_rules=dict(_count(r for _, _, r in reg.merges)),
        spine_sdf_threshold=f"{tree.spine_sdf_threshold:.6g}",
        parts=len(tree.kinds),
        part_labels=dict(_count(tree.kinds)),
        attachment_rule=tree.attachment_rule,
        label_rule=opts.label_rule,
        spine_rule=_spine_rule_text(opts, reg),
        too_long_for_spine=reg.too_long_for_spine,
    )
    for case in reg.cases:
        log.setdefault(_case_key(case), []).append(case)
    log["spine_merge_counts"] = dict(_count(c["kind"] for c in log.get("spine_merges", [])))
    _neck_count(log, opts)
    guidance = None
    if points is not None:
        done()
        done = stage("points")
        tree, guidance = _guide(vertices, faces, twin, sdf_values, areas, tree, points, opts, log)
    moved_tunnels = _TunnelReport()
    if opts.tunnels_to_spines:
        done()
        done = stage("tunnels")
        tree = _fix_tunnels(vertices, faces, twin, sdf_values, areas, tree, guidance, opts, log, moved_tunnels)
    tunnels_moved = _tunnels_moved(faces, tree)
    done()

    done = stage("cut")
    state = MeshState(vertices, faces, tree.labels)
    if guidance is not None:
        used = np.flatnonzero(guidance.used)
        used = used[~np.isin(used, list(guidance.unresolved))]
        state.pins = (guidance.seed_position[used], tree.labels[guidance.seed_face[used]])
    junctions = cut_and_cap(state, tree, opts, edge_junctions=moved_tunnels.edge_junctions)
    done()

    done = stage("assemble")
    necks = {}
    for c in log.get("neck_moves", []):
        for i in c["parts"]:
            if tree.kinds[i] == M.SPINE:
                c["spine"] = i
                if c["kind"] == "neck_moved":
                    necks[i] = {"ratio": c["ratio"], "share_moved": c["share_moved"]}
    parts = []
    built = assemble_parts(state, junctions, len(tree.kinds))
    face_sdf = sdf_values[state.origin]
    for i, (pv, pf, _, n_surf) in enumerate(built):
        caps = {}
        start = n_surf
        for j in junctions:
            if i in j.parts:
                caps[j.id] = (start, len(j.cap_triangles))
                start += len(j.cap_triangles)
        m = trimesh.Trimesh(pv, pf, process=False)
        sel = state.labels == i
        area_w = _face_areas(state.vertices, state.faces[sel])
        parts.append(Part(
            id=i, label=tree.kinds[i], mesh=m, surface_faces=n_surf,
            volume=signed_volume(pv, pf), area=float(m.area),
            mean_sdf=float(np.average(face_sdf[sel], weights=area_w)) if area_w.sum() > 0 else 0.0,
            caps=caps,
            face_sdf=face_sdf[sel].astype(np.float32),
            section=(guidance.section_name(tree.sections[i]) if guidance is not None and tree.sections else None),
            has_points=(tree.sections[i] >= 0) if guidance is not None and tree.sections else None,
            tunnels_from=moved_tunnels.records.get(i),
            neck_moved=necks.get(i),
        ))
    for k, i in enumerate(sorted(moved_tunnels.new_parts), start=1):
        parts[i].section = f"{TN.HOLE_PREFIX}{k}"  # D-34: a new spine made from a tunnel
        parts[i].has_points = False if guidance is not None else None
    if guidance is not None:
        _name_spines_without_points(parts, log)
    for c in log.get("neck_moves", []):  # D-30: name the spine (its final name, NP ones included)
        if "spine" in c:
            c["spine"] = parts[c["spine"]].section or f"part {c['spine']}"
    empty_in_seg: list[int] = []
    face_parts = _labels_on_input(state, len(faces), empty_in_seg)
    if empty_in_seg:
        log["segment_seg_empty_parts"] = empty_in_seg
        if verbose:
            print(f"[neuromesh] warning: parts {empty_in_seg} have no face in segment.seg", flush=True)
    done()

    done = stage("mixed")
    from .mixed import detect_mixed_parts

    attach = {j.parts[1]: j.parts[0] for j in junctions if j.kind == "attachment"}
    edge_vol = getattr(state, "edge_volumes", None)
    mixed = detect_mixed_parts(state.vertices, state.faces, state.labels, face_sdf, tree.kinds, attach,
                               np.stack([vertices.min(0), vertices.max(0)]), edge_volumes=edge_vol,
                               volumes=getattr(state, "plane_volumes", None))
    log["mixed_part_rules"] = dict(_count(w["signal"] for w in mixed))
    log["tunnels_in_non_spine"] = sum(w.get("tunnels", 0) for w in mixed)
    done()

    point_records = None
    if guidance is not None:
        done = stage("point_check")
        point_records = _point_records(state, parts, guidance, points, opts, log)
        done()
    result = PartitionResult(parts, junctions, face_parts, sdf_values, segs, opts, report, input_volume,
                             log=log, timings=timings, mixed_part_warnings=mixed, tunnels_moved=tunnels_moved,
                             point_records=point_records,
                             tunnel_lines=moved_tunnels.lines(parts))
    done = stage("checks")
    result.run_checks()
    done()
    return result


def _guide(vertices, faces, twin, sdf_values, areas, shape_tree: M.PartGraph, points, opts, log):
    """D-21: spread the points' sections over the surface and rebuild the part graph from them.

    The shape-based partition (``shape_tree``) still supplies the spines that hold no
    point; everything else follows the points."""
    log["shape_parts"] = dict(_count(shape_tree.kinds))  # the shape-only partition the guidance starts from
    g = PT.guide_labels(vertices, faces, twin, sdf_values, points, shape_labels=shape_tree.labels,
                        shape_kinds=shape_tree.kinds, max_distance=opts.point_max_distance,
                        tie_distance=opts.point_tie_distance, beta=opts.point_beta, gamma=opts.point_gamma,
                        min_piece_faces=opts.min_faces)
    annotated = g.names[: g.n_annotated]
    if PT.SOMA not in annotated:
        raise PT.PointsError("point guidance needs soma points (a section named soma)")
    soma = annotated.index(PT.SOMA)
    tree = M.build_part_graph(vertices, faces, twin, g.labels, soma, sdf_values, areas,
                              rule=opts.kind_rule(), min_faces=opts.min_faces, merge_dents=opts.merge_dents,
                              seed_section=g.seed_section, section_kinds=[PT.section_kind(s) for s in annotated])
    reg = tree.report
    out = np.flatnonzero(~g.used)
    nm = opts.point_pixel_nm
    log.update(
        points_source=points.source,
        points_total=len(points),
        points_used=int(g.used.sum()),
        points_outliers=len(out),
        point_max_distance=f"{opts.point_max_distance:g} ({opts.point_max_distance * nm:.0f} nm)",
        point_distance_median=f"{np.median(g.snap.distance[g.used]):.3g} ({np.median(g.snap.distance[g.used]) * nm:.0f} nm)",
        point_sections=g.n_annotated,
        point_unannotated_spines=len(g.names) - g.n_annotated,
        point_seed_conflicts=g.seed_conflicts,
        point_islands_moved=g.islands_moved,
        point_tie_distance=f"{opts.point_tie_distance:g} ({opts.point_tie_distance * nm:.0f} nm)",
        point_resnapped=[f"row {i + 2} {points.sections[i]}" for i in g.resnapped],
        points_unresolved=len(g.unresolved),
        point_split_sections=g.split_sections,
        point_walk=f"random walker, beta {opts.point_beta:g} gamma {opts.point_gamma:g}",
        parts=len(tree.kinds),
        part_labels=dict(_count(tree.kinds)),
        regularize_faces_moved=reg.faces_moved,
        regularize_pinches=reg.pinches_fixed,
        regularize_triple_fixes=reg.triple_fixes,
        regularize_merges=len(reg.merges),
        regularize_merge_rules=dict(_count(r for _, _, r in reg.merges)),
    )
    outliers = {}
    for i in out.tolist():
        outliers.setdefault(points.sections[i], []).append(round(float(g.snap.distance[i]), 1))
    log["point_outliers_by_section"] = outliers
    for key in ("spine_merges", "handle_cases", "neck_moves"):
        log.pop(key, None)
    for case in reg.cases:
        log.setdefault(_case_key(case), []).append(case)
    log["spine_merge_counts"] = dict(_count(c["kind"] for c in log.get("spine_merges", [])))
    _neck_count(log, opts)
    sec_parts: dict[str, list[int]] = {}
    for i, s in enumerate(tree.sections):
        if s >= 0:
            sec_parts.setdefault(annotated[s], []).append(i)
    log["point_section_parts"] = sec_parts
    missing = [s for s in annotated if s not in sec_parts]
    if missing:
        log["point_sections_without_part"] = missing
    return tree, g


NO_POINTS_PREFIX = "spine NP"  # D-28: "spine NP1", "spine NP2", ... (NP = no points)


def _name_spines_without_points(parts: list[Part], log: dict) -> None:
    """D-28: a spine part holding no point that guided the partition (no seed: outliers and
    unresolved points do not count) keeps its spine label and is named
    ``spine NP<n>``, numbered by part id, so it is easy to tell from annotated spines."""
    k = 0
    for p in parts:
        if p.label == M.SPINE and not p.has_points and not (p.section or "").startswith(TN.HOLE_PREFIX):
            k += 1
            p.section = f"{NO_POINTS_PREFIX}{k}"
    log["point_spines_without_points"] = (
        f"{k} of {sum(p.label == M.SPINE for p in parts)} spines hold no point that guided the partition (points too far from the surface, "
        f"and unresolved points, do not count; named {NO_POINTS_PREFIX}1..{k})"
        if k else f"0 of {sum(p.label == M.SPINE for p in parts)} spines")


def _point_records(state, parts, g: PT.Guidance, points, opts, log) -> list[dict]:
    """Where each point ends up on the final parts' surfaces (caps excluded).

    A point agrees if the nearest spot of its own section's parts is no farther than its
    nearest surface spot plus ``point_tie_distance`` (its localization error); with the
    nearest spot itself on its section it agrees strictly."""
    snap = PT.snap_points(state.vertices, state.faces, points.xyz)
    section_of = [p.section for p in parts]
    by_section: dict[str, np.ndarray] = {}
    recs = []
    for i in range(len(points)):
        cand = sorted({int(state.labels[f]) for f in snap.candidates[i]})
        want = points.sections[i]
        good = [q for q in cand if section_of[q] == want]
        part = good[0] if good else cand[0]
        d_own = float(snap.distance[i]) if good else None
        if not good and g.used[i]:
            if want not in by_section:
                ids = [q for q, sec in enumerate(section_of) if sec == want]
                by_section[want] = np.flatnonzero(np.isin(state.labels, ids))
            fs = by_section[want]
            if len(fs):
                V, F = state.vertices, state.faces
                q = PT._closest_on_triangles(np.repeat(points.xyz[i][None], len(fs), 0), V[F[fs, 0]],
                                             V[F[fs, 1]], V[F[fs, 2]])
                d = np.linalg.norm(q - points.xyz[i], axis=1)
                j = int(np.argmin(d))
                d_own = float(d[j])
                if d_own <= snap.distance[i] + opts.point_tie_distance:
                    part = int(state.labels[fs[j]])
                    good = [part]
        recs.append({
            "row": i + 2,  # line in the CSV (header is line 1)
            "object_name": points.names[i],
            "section": want,
            "position": [round(float(x), 3) for x in points.xyz[i]],  # mesh units
            "distance": round(float(snap.distance[i]), 3),
            "distance_nm": round(float(snap.distance[i]) * opts.point_pixel_nm, 1),
            "distance_to_section": None if d_own is None else round(d_own, 3),
            "outside": bool(snap.outside[i]),
            "used": bool(g.used[i]),
            "unresolved": g.unresolved.get(i),
            "part": part,
            "part_label": parts[part].label,
            "part_section": section_of[part],
            "agrees": bool(good),
        })
    used = [r for r in recs if r["used"]]
    log["point_unresolved"] = [f"row {r['row']} {r['section']}: {r['unresolved']}" for r in used if r["unresolved"]]
    near = sum(r["agrees"] and r["distance_to_section"] == r["distance"] for r in used)
    log["points_agreeing"] = (f"{sum(r['agrees'] for r in used)} of {len(used)} ({near} on their nearest spot, "
                              f"{sum(r['agrees'] for r in used) - near} within the tie distance; "
                              f"{sum(bool(r['unresolved']) for r in used)} unresolved)")
    # Sections whose points were all too far from the surface get no part: name the part
    # most of them are nearest to (it may be that section's structure, e.g. a "spine NP<n>").
    far = {}
    for r in recs:
        far.setdefault(r["section"], []).append(r)
    lost = []
    for sec, rs in sorted(far.items(), key=lambda kv: PT._section_order(kv[0])):
        if any(r["used"] for r in rs):
            continue
        near_parts = _count(r["part"] for r in rs)
        q = max(sorted(near_parts), key=lambda q: near_parts[q])
        name = parts[q].section or f"part {q} ({parts[q].label})"
        lost.append(f"{sec}: all {len(rs)} points too far from the surface; {near_parts[q]} nearest {name}")
    if lost:
        log["point_sections_all_too_far"] = lost
    return recs


@dataclass
class _TunnelReport:
    """D-34 outcome, in the final part ids; the log lines are written once the parts have their names."""

    entries: list[dict] = field(default_factory=list)  # one per tunnel: part, and target/faces/new or reason
    records: dict[int, list[dict]] = field(default_factory=dict)  # spine part id -> what it took (parts.json)
    new_parts: list[int] = field(default_factory=list)  # new spine parts made from a tunnel
    edge_junctions: set[int] = field(default_factory=set)  # junctions (graph order) that keep their edge boundary

    def lines(self, parts: list[Part]) -> list[str]:
        def name(pid):
            p = parts[pid]
            return f"part {pid} ({p.label}{', ' + p.section if p.section else ''})"

        out = []
        for e in self.entries:
            if "target" in e:
                out.append(f"tunnel in {name(e['part'])}: moved {e['faces']} faces into "
                           f"{'new ' if e['new'] else ''}spine {name(e['target'])}")
            else:
                out.append(f"tunnel in {name(e['part'])}: left: {e['reason']}")
        return out


def _fix_tunnels(vertices, faces, twin, sdf_values, areas, tree: M.PartGraph, guidance, opts, log,
                 report: _TunnelReport) -> M.PartGraph:
    """D-34 (see ``neuromesh.partition.tunnels``): move every tunnel in a soma/dendrite part into a
    spine, then rebuild the part graph so the junctions are recut.  Fills ``report``.  A move is undone
    if the rebuilt graph does not lose exactly its tunnel, the patch does not end up in a spine, or a
    face away from the patch changes part: all moves are tried together first, and if that fails, one
    at a time."""
    seed = guidance.seed_section if guidance is not None else None
    res = TN.move_tunnels(vertices, faces, twin, tree, seed_section=seed, min_faces=opts.min_faces)
    total = sum(res.tunnels.values())
    kinds = None
    if guidance is not None:
        kinds = [PT.section_kind(s) for s in guidance.names[: guidance.n_annotated]]

    def attempt(moves):
        labels = tree.labels.copy()
        ids, n = {}, len(tree.kinds)
        for m in moves:
            if m.new:
                ids[m.target] = n + len(ids)
            labels[m.faces] = ids.get(m.target, m.target)
        mask = np.zeros(len(faces), dtype=bool)
        for m in moves:
            mask[m.faces] = True
        try:
            # D-30 off: the labels already hold every neck move; a new one here could only undo a
            # tunnel move or change faces away from the patch (which _tunnel_check rejects)
            new = M.build_part_graph(vertices, faces, twin, labels, 0, sdf_values, areas,
                                     rule=opts.kind_rule_without_neck(), min_faces=opts.min_faces, merge_dents=opts.merge_dents,
                                     seed_section=seed, section_kinds=kinds, spine_faces=mask)
        except RuntimeError as exc:
            return None, f"rebuilding the parts failed ({exc})"
        new, kept = _keep_part_ids(new, list(tree.kinds) + [M.SPINE] * len(ids), labels)
        return new, _tunnel_check(faces, tree, new, labels, moves, kept)

    new, why = tree, None
    accepted = res.moves
    failed: list[tuple[TN.Move, str]] = []
    if res.moves:
        new, why = attempt(res.moves)
        if why:  # find the move(s) at fault: add them one at a time
            accepted, new = [], tree
            for m in res.moves:
                g, w = attempt(accepted + [m])
                if w:
                    failed.append((m, w))
                else:
                    accepted, new = accepted + [m], g
    log["tunnels_to_spines"] = (f"moved {len(accepted)} of {total} tunnel(s) in soma/dendrite parts into spines "
                                f"({sum(m.new for m in accepted)} new spine part(s))")
    if accepted and tree.small_spine_faces is not None:
        new.small_spine_faces = new.small_spine_faces | tree.small_spine_faces
    final = lambda fs: int(np.bincount(new.labels[fs]).argmax())  # noqa: E731
    for m in accepted:
        pid, tid = final(np.flatnonzero(tree.labels == m.part)), final(m.faces)
        report.entries.append({"part": pid, "target": tid, "faces": int(len(m.faces)), "new": m.new})
        report.records.setdefault(tid, []).append({"from_part": pid, "faces": int(len(m.faces))})
        if m.new:
            report.new_parts.append(tid)
    if accepted:
        verts = np.unique(faces[np.concatenate([m.faces for m in accepted])])
        report.edge_junctions = {i for i, j in enumerate(new.junctions) if np.isin(j.vertices, verts).any()}
    for m, w in failed:
        report.entries.append({"part": final(np.flatnonzero(tree.labels == m.part)), "reason": f"the move was undone ({w})"})
    for p, reasons in res.left.items():
        for w in reasons:
            report.entries.append({"part": final(np.flatnonzero(tree.labels == p)), "reason": w})
    report.entries.sort(key=lambda e: e["part"])
    return new


def _keep_part_ids(new: M.PartGraph, kinds: list[str], labels: np.ndarray) -> tuple[M.PartGraph, bool]:
    """Give the rebuilt graph's parts their ids from ``labels`` (the id per face it was built from; its
    parts' kinds are ``kinds``), when every part maps to one of them of the same kind and the
    attachment tree keeps parents numbered before children; otherwise keep the rebuild's numbering."""
    n = len(new.kinds)
    if n != len(kinds):
        return new, False
    perm = np.array([np.bincount(labels[new.labels == i], minlength=n).argmax() for i in range(n)])
    if len(set(perm.tolist())) != n or any(new.kinds[i] != kinds[perm[i]] for i in range(n)):
        return new, False
    parent = [-1] * n
    for i in range(n):
        if new.parent[i] >= 0:
            parent[perm[i]] = int(perm[new.parent[i]])
            if parent[perm[i]] >= perm[i]:
                return new, False
    inv = np.argsort(perm)
    att = [M.JunctionSpec(int(perm[j.parent]), int(perm[j.child]), j.kind, j.vertices) for j in new.junctions]
    att = (sorted([j for j in att if j.kind == M.ATTACHMENT], key=lambda j: j.child)
           + sorted([j for j in att if j.kind != M.ATTACHMENT], key=lambda j: (j.parent, j.child)))
    return M.PartGraph(perm[new.labels], [new.kinds[i] for i in inv], parent, att, new.median_sdf[inv],
                       new.face_count[inv], new.spine_sdf_threshold, new.report,
                       small_spine_faces=new.small_spine_faces,
                       sections=None if new.sections is None else [new.sections[i] for i in inv],
                       attachment_rule=new.attachment_rule), True


def _tunnel_check(faces, old: M.PartGraph, new: M.PartGraph, labels: np.ndarray, moves, kept_ids: bool) -> str | None:
    """Why the rebuilt graph is not what the moves should give (None: it is)."""
    if not kept_ids:
        return "the rebuild changed which parts there are"
    for m in moves:
        if np.mean([new.kinds[x] == M.SPINE for x in new.labels[m.faces]]) < 0.9:
            return "the patch did not end up in a spine part"
    before = sum(M.patch_genus(faces[old.labels == p]) for p in range(len(old.kinds)) if old.kinds[p] != M.SPINE)
    after = sum(M.patch_genus(faces[new.labels == p]) for p in range(len(new.kinds)) if new.kinds[p] != M.SPINE)
    if after != before - len(moves):
        return f"soma/dendrite parts went from {before} to {after} tunnel(s), not {before - len(moves)}"
    # faces away from the moved patches (beyond the faces sharing a point with them) keep their part
    near = TN.vertex_neighbours(faces, np.concatenate([m.faces for m in moves]))
    away = np.ones(len(faces), dtype=bool)
    away[near] = False
    changed = int((new.labels[away] != labels[away]).sum())
    if changed:
        return f"{changed} face(s) away from the patch changed part"
    return None


def _tunnels_moved(faces: np.ndarray, tree: M.PartGraph) -> list[str]:
    """Tunnels occur only in spines: a soma/dendrite part must not gain genus from the
    spines D-16 (small) and D-20 (field-of-view caps) merged into it, or from the spine
    bases D-30 gave it.  Compares the genus of each such part's surface patch with and
    without the merged-in faces.  (The input's own tunnels stay where they are:
    on real meshes the soma and dendrite patches already have genus > 0.)"""
    mask = tree.small_spine_faces
    out = []
    if mask is None or not mask.any():
        return out
    for p in np.unique(tree.labels[mask]).tolist():
        if tree.kinds[p] == M.SPINE:
            continue
        sel = tree.labels == p
        g_all = M.patch_genus(faces[sel])
        g_own = M.patch_genus(faces[sel & ~mask])
        if g_all > g_own:
            out.append(f"D-16/D-20/D-30 part {p} ({tree.kinds[p]}): merged spines or spine bases added "
                       f"{g_all - g_own} tunnel(s)")
    return out


def _spine_rule_text(opts: PartitionOptions, reg) -> str:
    length = (f", length <= {opts.spine_max_length:g} soma radii ({reg.spine_max_length:.6g})"
              if reg.spine_max_length is not None else "")
    small = (f"; spines under {opts.spine_min_area_fraction:g} of the surface join their parent"
             if opts.spine_min_area_fraction and opts.spine_min_area_fraction > 0 else "")
    if opts.label_rule == "structure":
        return (f"dendrite = part or protrusion with area > {opts.spine_max_area_fraction:g} of the surface"
                f"{length.replace('length <=', 'or length >')}, and the parts on its path to the soma; "
                f"every other connected group of parts = one spine{small}")
    return (f"median SDF < p{opts.spine_sdf_percentile:g} of part medians, area <= "
            f"{opts.spine_max_area_fraction:g} of the surface, >= {opts.min_spine_faces} faces{length}{small}")


def _case_key(case: dict) -> str:
    if case["kind"].startswith("neck_"):
        return "neck_moves"
    return "spine_merges" if case["kind"].startswith(("spine_", "fov_cap_")) else "handle_cases"


def _neck_count(log: dict, opts: PartitionOptions) -> None:
    """D-30 summary line: how many spines had their base moved out to the neck."""
    if not opts.spine_neck_ratio or opts.spine_neck_ratio <= 0:
        log["neck_rule"] = "off"
        return
    cs = log.get("neck_moves", [])
    log["neck_rule"] = (f"neck ring <= {opts.spine_neck_ratio:g} of the base ring: "
                        f"{sum(c['kind'] == 'neck_moved' for c in cs)} moved, "
                        f"{sum(c['kind'] == 'neck_kept' for c in cs)} kept")


def _warning_text(w: dict) -> str:
    return f"part {w['part']} ({w['label']}) {w['signal']}: {w['detail']}"


def cut_and_cap(state: MeshState, tree: M.PartGraph, opts: PartitionOptions,
                edge_junctions: set[int] = frozenset()) -> list[Junction]:
    """Cut and cap every junction.  ``edge_junctions``: junctions (by index) that keep their edge boundary
    (D-34: the loops a moved tunnel patch touches; a plane there could hand the tunnel back to its part)."""
    from .plane import PlaneCutRejected, plane_cut

    specs = tree.junctions
    loops = [s.vertices for s in specs]
    reasons: dict[int, str] = {}
    normals: dict[int, np.ndarray] = {}
    if opts.cut_mode == "plane":
        volumes = _closed_part_volumes(state, specs, len(tree.kinds))
        reference = dict(volumes)  # edge-mode volumes: plane cuts may change each by at most 25% in total
        state.edge_volumes = reference
        state.plane_volumes = volumes  # updated by each plane cut (same fan-cap measure as the reference)
        for jid, spec in enumerate(specs):
            # Earlier cuts never move this loop: a cut touching another part's
            # vertices, or another loop of its own pair, is rejected.
            if jid in edge_junctions:
                reasons[jid] = "D-34: a tunnel moved across this boundary; the cut keeps it"
                continue
            try:
                res = plane_cut(state, spec.parent, spec.child, loops[jid], band=opts.plane_band,
                                part_volumes=volumes, reference_volumes=reference)
            except (PlaneCutRejected, RuntimeError) as exc:
                reasons[jid] = str(exc)
                continue
            normals[jid] = res.normal
            loops[jid] = res.loop_vertices
    junctions = []
    for jid, spec in enumerate(specs):
        if jid in normals:
            j = make_cap(state, jid, spec.parent, spec.child, "plane", plane_normal=normals[jid],
                         vertices=loops[jid], kind=spec.kind)
        else:
            j = make_cap(state, jid, spec.parent, spec.child, "edge", vertices=loops[jid], kind=spec.kind)
            j.fallback_reason = reasons.get(jid)
        junctions.append(j)
    if opts.check_caps and junctions:
        count_cap_surface_hits(junctions, state)
    return junctions


def _closed_part_volumes(state: MeshState, specs, n_parts: int) -> dict:
    """Volume of every part closed with fan caps on its current loops (for plane-cut checks)."""
    from .plane import _fan_volume

    t = state.vertices[state.faces]
    fv = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6.0
    vol = np.bincount(state.labels, weights=fv, minlength=n_parts).astype(float)
    for s in specs:
        cap_parent = _fan_volume(state.vertices[s.vertices])
        vol[s.parent] += cap_parent
        vol[s.child] -= cap_parent
    return dict(enumerate(vol.tolist()))


def _count(items):
    out: dict = {}
    for x in items:
        out[x] = out.get(x, 0) + 1
    return out


def _face_areas(v, f):
    t = v[f]
    return 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)


def _labels_on_input(state: MeshState, n_input: int, empty: list | None = None) -> np.ndarray:
    """Part id per input face (for ``segment.seg``).

    A face split by a plane cut goes to the part holding most of its area.  A part
    left with no whole input face this way (all its faces are pieces of split
    faces, e.g. a short spine cut flat) then claims the input face where it holds
    the largest share, from a part that keeps another face.  If no such face
    exists (every face it touches is the only face of another part), the part
    stays empty and its id is appended to ``empty`` (logged as
    ``segment_seg_empty_parts``).
    """
    area = _face_areas(state.vertices, state.faces)
    n_parts = int(state.labels.max()) + 1
    # area of each (input face, part) pair
    key = state.origin.astype(np.int64) * n_parts + state.labels
    uk, inv = np.unique(key, return_inverse=True)
    pa = np.bincount(inv, weights=area)
    face, part = uk // n_parts, uk % n_parts
    tot = np.bincount(face, weights=pa, minlength=n_input)
    share = pa / np.maximum(tot[face], 1e-300)
    # per input face: the part with the largest share (ties: lower part id)
    order = np.lexsort((-part, share, face))  # last per face = largest share, lowest id
    last = np.ones(len(order), dtype=bool)
    last[:-1] = face[order][1:] != face[order][:-1]
    out = np.full(n_input, -1, dtype=np.int64)
    out[face[order][last]] = part[order][last]
    counts = np.bincount(out[out >= 0], minlength=n_parts)
    for p in np.flatnonzero(counts == 0):
        cand = np.flatnonzero(part == p)
        for k in cand[np.argsort(-share[cand], kind="stable")]:
            owner = out[face[k]]
            if owner < 0 or counts[owner] > 1:
                if owner >= 0:
                    counts[owner] -= 1
                out[face[k]] = p
                counts[p] += 1
                break
        else:
            # every input face it touches belongs to a part with no other face
            if empty is not None:
                empty.append(int(p))
    return out
