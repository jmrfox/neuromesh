"""``partition_mesh``: SDF -> segment -> merge + label -> cut + cap."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import trimesh

from . import merge as M
from .checks import CheckReport, check_partition, signed_volume
from .cut import Junction, MeshState, assemble_parts, count_cap_surface_hits, make_cap
from .io import InputReport, validate_mesh, write_obj, write_seg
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
    soma_rule: str = "thick_area"  # or "faces" (C++: largest segment by face count)
    merge_dents: bool = True  # a leaf with non-positive closed volume (flat/concave patch) joins its neighbour
    leaf_stub_into_soma: bool = False  # C++ merges small thick leaves into the soma (D-10: keep them)
    # plane cut
    plane_band: float = 2.0  # search radius around the loop, in loop radii
    check_caps: bool = True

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
        )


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

    def run_checks(self) -> CheckReport:
        self.checks = check_partition(
            [(p.mesh.vertices, p.mesh.faces) for p in self.parts],
            [p.caps for p in self.parts],
            [j.to_record() for j in self.junctions],
            self.input_volume,
            labels=[p.label for p in self.parts],
        )
        if self.tunnels_moved:
            self.checks.no_tunnel_moved = False
            self.checks.failures += self.tunnels_moved
        self.checks.warnings = [_warning_text(w) for w in self.mixed_part_warnings]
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
            records.append({
                "id": p.id,
                "label": p.label,
                "faces": int(p.surface_faces),
                "volume": float(p.volume),
                "area": float(p.area),
                "mean_sdf": float(p.mean_sdf),
                "file": f"parts/{p.filename}",
                "caps": [
                    {"junction": int(j), "first_face": int(s), "face_count": int(k)}
                    for j, (s, k) in sorted(p.caps.items())
                ],
            })
        (out / "parts.json").write_text(
            json.dumps({"input_volume": float(self.input_volume), "parts": records}, indent=2)
        )
        (out / "junctions.json").write_text(
            json.dumps({"junctions": [j.to_record() for j in self.junctions]}, indent=2)
        )
        write_seg(out / "segment.seg", self.face_parts)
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
    **options,
) -> PartitionResult:
    """Partition a closed, single-piece neuron surface into labelled closed parts.

    ``sdf`` / ``segments`` may be given (per face of the validated mesh) to skip
    those stages, e.g. from C++ ``.sdf``/``.seg`` sidecars.  Other keyword
    arguments are ``PartitionOptions`` fields.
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
    tree = M.build_part_graph(vertices, faces, twin, mr.labels, mr.soma_segment, sdf_values, areas,
                              rule=opts.kind_rule(), min_faces=opts.min_faces, merge_dents=opts.merge_dents)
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
        key = "spine_merges" if case["kind"].startswith(("spine_", "fov_cap_")) else "handle_cases"
        log.setdefault(key, []).append(case)
    log["spine_merge_counts"] = dict(_count(c["kind"] for c in log.get("spine_merges", [])))
    tunnels_moved = _tunnels_moved(faces, tree)
    done()

    done = stage("cut")
    state = MeshState(vertices, faces, tree.labels)
    junctions = cut_and_cap(state, tree, opts)
    done()

    done = stage("assemble")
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
        ))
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

    result = PartitionResult(parts, junctions, face_parts, sdf_values, segs, opts, report, input_volume,
                             log=log, timings=timings, mixed_part_warnings=mixed, tunnels_moved=tunnels_moved)
    done = stage("checks")
    result.run_checks()
    done()
    return result


def _tunnels_moved(faces: np.ndarray, tree: M.PartGraph) -> list[str]:
    """Tunnels occur only in spines: a soma/dendrite part must not gain genus from the
    spines D-16 (small) and D-20 (field-of-view caps) merged into it.  Compares the genus of each such part's surface patch
    with and without the merged-in faces.  (The input's own tunnels stay where they are:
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
            out.append(f"D-16/D-20 part {p} ({tree.kinds[p]}): merged spines added {g_all - g_own} tunnel(s)")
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


def _warning_text(w: dict) -> str:
    return f"part {w['part']} ({w['label']}) {w['signal']}: {w['detail']}"


def cut_and_cap(state: MeshState, tree: M.PartGraph, opts: PartitionOptions) -> list[Junction]:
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
