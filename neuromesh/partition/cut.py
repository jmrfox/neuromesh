"""Cutting and capping: closed parts that share one identical cap per junction.

Both modes end with the same step.  The boundary between a parent and a child
part is one closed loop of mesh edges.  It is triangulated once, and the same
triangles (same vertex ids, so the same coordinates bit for bit) close both
parts: as-is for the child, flipped for the parent.

``cut_mode="edge"`` uses the boundary the segmentation produced.
``cut_mode="plane"`` first moves the boundary onto a plane fitted to it (see
``plane_cut``), splitting the triangles the plane crosses, so the cap is flat.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .polygon import cap_geometry, fit_plane, triangulate_loop
from .topology import halfedges, trace_loops


@dataclass
class Junction:
    """One cut between a parent part (closer to the soma) and a child part."""

    id: int
    parts: tuple[int, int]  # (parent, child)
    point: np.ndarray  # X: area-weighted centroid of the cap
    normal: np.ndarray  # unit, from parent into child
    area: float
    equivalent_radius: float  # sqrt(area / pi)
    perimeter: float
    mode: str  # "plane" or "edge"
    planarity_rms: float  # RMS distance of the loop from its best-fit plane
    kind: str = "attachment"  # "attachment" (tree edge) or "contact" (extra loop of a handle)
    loop_vertices: np.ndarray = field(repr=False, default=None)  # global vertex ids, parent's direction
    cap_triangles: np.ndarray = field(repr=False, default=None)  # global vertex ids, facing out of the parent
    triangulation: str = "earcut"  # or "fan" (an extra centre vertex)
    cap_surface_hits: int = 0  # cap diagonals that pass through the surface
    fallback_reason: str | None = None  # why a requested plane cut fell back to edge

    def to_record(self) -> dict:
        return {
            "id": int(self.id),
            "parts": [int(self.parts[0]), int(self.parts[1])],
            "point": [float(x) for x in self.point],
            "normal": [float(x) for x in self.normal],
            "area": float(self.area),
            "equivalent_radius": float(self.equivalent_radius),
            "perimeter": float(self.perimeter),
            "mode": self.mode,
            "planarity_rms": float(self.planarity_rms),
            "kind": self.kind,
        }


class MeshState:
    """Mutable vertices/faces/labels shared by all cuts (plane cuts add vertices)."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray, labels: np.ndarray):
        # own copies: plane cuts move snapped vertices and relabel faces in place
        self.vertices = np.array(vertices, dtype=np.float64)
        self.faces = np.array(faces, dtype=np.int64)
        self.labels = np.array(labels, dtype=np.int64)
        self.origin = np.arange(len(self.faces))  # input face each face came from
        self._twin = None

    @property
    def twin(self) -> np.ndarray:
        if self._twin is None:
            from .topology import twin_halfedges

            self._twin = twin_halfedges(self.faces, len(self.vertices))
        return self._twin

    def invalidate(self):
        self._twin = None

    def add_vertices(self, pts: np.ndarray) -> np.ndarray:
        start = len(self.vertices)
        self.vertices = np.vstack([self.vertices, pts])
        return np.arange(start, start + len(pts))


def pair_loops(state: MeshState, parent: int, child: int):
    """All boundary loops between ``parent`` and ``child`` (parent's direction)."""
    twin = state.twin
    h = np.arange(len(twin))
    own = state.labels[h // 3]
    other = state.labels[twin // 3]
    hes = h[(own == parent) & (other == child)]
    src, tgt = halfedges(state.faces)
    return trace_loops(hes, src, tgt)


def junction_loop(state: MeshState, parent: int, child: int, vertices: np.ndarray | None = None):
    """The loop between ``parent`` and ``child`` that best matches ``vertices``
    (or the only one, if ``vertices`` is None)."""
    loops = pair_loops(state, parent, child)
    if not loops:
        raise RuntimeError(f"parts {parent} and {child} share no boundary loop")
    if vertices is None:
        if len(loops) != 1:
            raise RuntimeError(f"parts {parent} and {child} share {len(loops)} loops")
        return loops[0]
    want = set(np.asarray(vertices).tolist())
    score = [len(want & set(l.vertices.tolist())) / len(want | set(l.vertices.tolist())) for l in loops]
    best = int(np.argmax(score))
    if score[best] == 0:
        raise RuntimeError(f"no loop between parts {parent} and {child} matches the junction")
    return loops[best]


def make_cap(
    state: MeshState,
    jid: int,
    parent: int,
    child: int,
    mode: str,
    plane_normal: np.ndarray | None = None,
    vertices: np.ndarray | None = None,
    kind: str = "attachment",
) -> Junction:
    """Triangulate the parent/child loop once and describe the junction."""
    loop = junction_loop(state, parent, child, vertices)
    lv = loop.vertices
    pts = state.vertices[lv]
    tri = triangulate_loop(pts, normal=plane_normal)
    if tri.center is None and _reuses_mesh_edge(state, lv, tri.triangles):
        tri = triangulate_loop(pts, normal=plane_normal, force_fan=True)
    if tri.center is not None:
        centre_id = state.add_vertices(tri.center[None, :])[0]
        ids = np.concatenate([lv, [centre_id]])
    else:
        ids = lv
    # triangulate_loop follows the loop (parent's halfedge direction), which is
    # how the child's cap must run; the parent's cap is the flipped copy.
    cap_parent = ids[tri.triangles][:, ::-1]
    point, normal, area = cap_geometry(state.vertices, cap_parent)
    seg = pts - np.roll(pts, -1, axis=0)
    perimeter = float(np.linalg.norm(seg, axis=1).sum())
    fit = fit_plane(pts)
    return Junction(
        id=jid,
        parts=(parent, child),
        point=point,
        normal=normal,
        area=area,
        equivalent_radius=math.sqrt(area / math.pi) if area > 0 else 0.0,
        perimeter=perimeter,
        mode=mode,
        planarity_rms=fit.rms,
        loop_vertices=lv,
        cap_triangles=cap_parent,
        triangulation=tri.method,
        kind=kind,
    )


def _reuses_mesh_edge(state: MeshState, lv: np.ndarray, tris: np.ndarray) -> bool:
    """True if a cap diagonal joins two loop vertices already joined by a mesh edge."""
    t = lv[tris]
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    nv = np.int64(len(state.vertices))
    keys = np.unique(e[:, 0] * nv + e[:, 1])
    on_loop = np.isin(state.faces, lv)
    near = state.faces[on_loop.sum(1) >= 2]
    me = np.sort(np.concatenate([near[:, [0, 1]], near[:, [1, 2]], near[:, [2, 0]]]), axis=1)
    loop_e = np.sort(np.stack([lv, np.roll(lv, -1)], 1), axis=1)
    mesh_keys = np.setdiff1d(me[:, 0] * nv + me[:, 1], loop_e[:, 0] * nv + loop_e[:, 1])
    return bool(np.isin(keys, mesh_keys).any())


def count_cap_surface_hits(junctions: list[Junction], state: MeshState, caster=None) -> None:
    """Count places where the surface passes through a cap (``cap_surface_hits``).

    - Plane caps: exact test.  A face that does not touch the loop and strictly
      straddles the cap plane crosses it along a segment; each such face whose
      segment lies inside the cap polygon is a hit (the surface pokes through).
    - Edge caps: each cap diagonal (cap edge not on the loop) is cast against the
      surface.  Hits on faces sharing a loop vertex, or within a small tolerance
      of the loop, are ignored: those are the surface meeting the cap at its rim.
    """
    from .polygon import plane_basis
    from .sdf import RayCaster

    V, F = state.vertices, state.faces
    caster_ = None
    for j in junctions:
        lv = np.asarray(j.loop_vertices)
        loop_set = np.zeros(len(V), dtype=bool)
        loop_set[lv] = True
        touches_loop = loop_set[F].any(axis=1)
        perim = float(np.linalg.norm(V[lv] - V[np.roll(lv, -1)], axis=1).sum())
        tol = 1e-3 * perim / max(len(lv), 1)  # ~1e-3 mean loop edge
        if j.mode == "plane":
            x, n = np.asarray(j.point), np.asarray(j.normal)
            u, w = plane_basis(n)
            poly = np.stack([(V[lv] - x) @ u, (V[lv] - x) @ w], axis=1)
            radius = float(np.linalg.norm(V[lv] - x, axis=1).max())
            sv = (V - x) @ n
            fs = sv[F]
            cand = (fs.min(1) < -tol) & (fs.max(1) > tol) & ~touches_loop
            if cand.any():
                cent = V[F[cand]].mean(1)
                near = np.linalg.norm(cent - x, axis=1) < radius * 1.5
                cand_idx = np.flatnonzero(cand)[near]
            else:
                cand_idx = np.zeros(0, dtype=np.int64)
            hits = 0
            for f in cand_idx.tolist():
                tri, st = V[F[f]], fs[f]
                pts = []
                for a, b in ((0, 1), (1, 2), (2, 0)):
                    if st[a] * st[b] < 0:
                        t = st[a] / (st[a] - st[b])
                        q = tri[a] + t * (tri[b] - tri[a]) - x
                        pts.append((q @ u, q @ w))
                if any(_inside_away_from_rim(np.array(q), poly, tol) for q in pts):
                    hits += 1
            j.cap_surface_hits = hits
            continue
        t = j.cap_triangles
        e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
        e = np.unique(np.sort(e, axis=1), axis=0)
        loop_e = np.sort(np.stack([lv, np.roll(lv, -1)], axis=1), axis=1)
        nv = np.int64(len(V))
        is_loop = np.isin(e[:, 0] * nv + e[:, 1], loop_e[:, 0] * nv + loop_e[:, 1])
        diag = e[~is_loop]
        if len(diag) == 0:
            j.cap_surface_hits = 0
            continue
        caster_ = caster_ or caster or RayCaster(V, F)
        a = V[diag[:, 0]]
        d = V[diag[:, 1]] - a
        length = np.linalg.norm(d, axis=1)
        ok = length > 0
        a, d, length = a[ok], d[ok] / length[ok, None], length[ok]
        start = 0.02 * length  # skip the ends, where the diagonal meets the rim
        t_hit, fid = caster_.first_hit(a + start[:, None] * d, d)
        hit = (fid >= 0) & (t_hit < 0.96 * length)
        if hit.any():
            hit &= ~touches_loop[np.maximum(fid, 0)]
        if hit.any():
            pts = a + (start + t_hit)[:, None] * d
            for k in np.flatnonzero(hit):
                if _distance_to_polyline(pts[k], V[lv]) < tol:
                    hit[k] = False
        j.cap_surface_hits = int(hit.sum())


def _distance_to_polyline(p: np.ndarray, loop: np.ndarray) -> float:
    a, b = loop, np.roll(loop, -1, axis=0)
    ab = b - a
    t = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-300), 0, 1)
    return float(np.linalg.norm(a + t[:, None] * ab - p, axis=1).min())


def _inside_away_from_rim(q: np.ndarray, poly: np.ndarray, tol: float) -> bool:
    from .checks import point_in_polygon_2d

    a, b = poly, np.roll(poly, -1, axis=0)
    ab = b - a
    t = np.clip(np.einsum("ij,ij->i", q - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-300), 0, 1)
    if np.linalg.norm(a + t[:, None] * ab - q, axis=1).min() < tol:
        return False
    return point_in_polygon_2d(q, poly)


def assemble_parts(state: MeshState, junctions: list[Junction], n_parts: int):
    """Closed (vertices, faces) per part plus its cap face ranges."""
    caps_by_part: dict[int, list[np.ndarray]] = {i: [] for i in range(n_parts)}
    for j in junctions:
        p, c = j.parts
        caps_by_part[p].append(j.cap_triangles)
        caps_by_part[c].append(j.cap_triangles[:, ::-1])
    order = np.argsort(state.labels, kind="stable")
    bounds = np.searchsorted(state.labels[order], np.arange(n_parts + 1))
    parts = []
    for i in range(n_parts):
        surf = state.faces[order[bounds[i] : bounds[i + 1]]]
        f = np.vstack([surf, *caps_by_part[i]]) if caps_by_part[i] else surf
        used, inv = np.unique(f, return_inverse=True)
        parts.append((state.vertices[used], inv.reshape(-1, 3), used, len(surf)))
    return parts
