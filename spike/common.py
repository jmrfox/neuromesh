"""D-18 spike: shared loading, downstream (merge + structure labels + D-13) and evaluation.

Not part of the package.  The cut stage is skipped: labels, spine count and
mixed-part warnings are all decided before cutting.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import trimesh

from neuromesh.partition import merge as M
from neuromesh.partition.io import read_seg, read_sdf
from neuromesh.partition.mixed import detect_mixed_parts
from neuromesh.partition.pipeline import PartitionOptions, _face_areas
from neuromesh.partition.topology import twin_halfedges

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".pane" / "scratch" / "spike"
MESH = Path("C:/Users/MainUser/Documents/Repos/neuromesh-cgal/data/output/cell_wrapped_simplified_1cc.obj")
SESSION = Path("C:/Users/MainUser/.pane/sessions/__orchestration_session_1a52f6c0-899d-4776-87da-8e894bc68a41__")
HINT_JSON = SESSION / "labels" / "part_labels_wrapped_v1.json"
HINT_SEG = SESSION / "viz" / "wrapped_plane_sdf" / "segment.seg"


class Mesh:
    def __init__(self, path=MESH):
        m = trimesh.load(str(path), process=False, force="mesh")
        self.v = np.asarray(m.vertices, dtype=np.float64)
        self.f = np.asarray(m.faces, dtype=np.int64)
        self.twin = twin_halfedges(self.f, len(self.v))
        self.area = _face_areas(self.v, self.f)
        self.sdf = read_sdf(path.with_suffix(".sdf"), len(self.f))
        self.bounds = np.stack([self.v.min(0), self.v.max(0)])


def hint_labels(n_faces: int) -> np.ndarray:
    """Per-face hint: 'soma' / 'dendrite' / 'spine' / 'unsure' (D-17: a hint, not ground truth)."""
    d = json.loads(HINT_JSON.read_text())
    lab = {p["id"]: p["label"] for p in d["parts"]}
    seg = read_seg(HINT_SEG, n_faces)
    out = np.array([lab[i] for i in range(max(lab) + 1)], dtype=object)[seg]
    return out, seg


def downstream(mesh: Mesh, segments: np.ndarray, sdf: np.ndarray | None = None, **opt):
    """merge_segments + build_part_graph (structure labels, D-15/16) + D-13 detector, as partition_mesh."""
    sdf = mesh.sdf if sdf is None else sdf
    opts = PartitionOptions(**opt)
    t = time.perf_counter()
    mr = M.merge_segments(segments, sdf, mesh.twin, opts.merge_options(), face_areas=mesh.area)
    tree = M.build_part_graph(mesh.v, mesh.f, mesh.twin, mr.labels, mr.soma_segment, sdf, mesh.area,
                              rule=opts.kind_rule(), min_faces=opts.min_faces, merge_dents=opts.merge_dents)
    t_merge = time.perf_counter() - t
    attach = {s.child: s.parent for s in tree.junctions if s.kind == M.ATTACHMENT}
    mixed = detect_mixed_parts(mesh.v, mesh.f, tree.labels, sdf, tree.kinds, attach, mesh.bounds)
    kinds = np.array(tree.kinds, dtype=object)
    return dict(tree=tree, face_kind=kinds[tree.labels], kinds=tree.kinds, mixed=mixed, t_merge=t_merge,
                segments_after_merge=mr.segments_after)


def evaluate(mesh: Mesh, hint: np.ndarray, hint_seg: np.ndarray, res: dict, geo_to_hint_spine=None) -> dict:
    """Agreement with the hint (unsure excluded), spine recovery, D-13 warning counts."""
    fk = res["face_kind"]
    a = mesh.area
    ok = hint != "unsure"
    agree = float(a[ok & (fk == hint)].sum() / a[ok].sum())
    per = {}
    for c in ("soma", "dendrite", "spine"):
        sel = ok & (hint == c)
        per[c] = float(a[sel & (fk == c)].sum() / a[sel].sum())
    # Hint spines recovered: a hint spine part whose area is >= 50% predicted spine.
    hs_ids = np.unique(hint_seg[hint == "spine"])
    rec = 0
    for i in hs_ids:
        sel = hint_seg == i
        rec += a[sel & (fk == "spine")].sum() >= 0.5 * a[sel].sum()
    # Predicted spine area outside hint spines: near a hint spine (base growth) vs far (false spine).
    extra = (fk == "spine") & (hint != "spine") & ok
    out = dict(agree=agree, **{f"recall_{c}": v for c, v in per.items()},
               spines=int(sum(k == "spine" for k in res["kinds"])),
               dendrites=int(sum(k == "dendrite" for k in res["kinds"])),
               parts=len(res["kinds"]), hint_spines_recovered=f"{rec}/{len(hs_ids)}",
               mixed=dict(Counter(w["signal"] for w in res["mixed"])))
    if geo_to_hint_spine is not None:
        near = extra & (geo_to_hint_spine < 300.0)  # mesh units (~0.3 um if nm)
        out["spine_area_outside_hint_near_um2"] = float(a[near].sum() / 1e6)
        out["spine_area_outside_hint_far_um2"] = float(a[extra & ~near].sum() / 1e6)
        miss = (hint == "spine") & (fk != "spine")
        out["hint_spine_area_missed_um2"] = float(a[miss].sum() / 1e6)
    return out
