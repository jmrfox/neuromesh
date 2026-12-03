"""Automated checks for requirements R3-R7 on a partition."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse.csgraph import connected_components

from .topology import face_adjacency_matrix, twin_halfedges


@dataclass
class CheckReport:
    r3_closed: bool = True  # every part watertight, consistently wound, positive volume
    r3_single_piece: bool = True
    r4_shared_caps: bool = True  # identical caps, opposite facing
    r5_junction_records: bool = True
    r6_volume_error: float = 0.0  # relative
    r6_ok: bool = True
    r7_tree: bool = True  # attachment junctions form a tree rooted at the soma
    contacts: int = 0  # contact junctions (extra loops of handles; not part of the tree)
    plane_x_on_cap: bool = True  # plane junctions: X in the cap plane and inside the cap
    failures: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return (
            self.r3_closed and self.r3_single_piece and self.r4_shared_caps and self.r5_junction_records
            and self.r6_ok and self.r7_tree and self.plane_x_on_cap
        )

    def summary(self) -> str:
        return (
            f"R3 closed={self.r3_closed} single_piece={self.r3_single_piece}; "
            f"R4 shared_caps={self.r4_shared_caps}; R5 records={self.r5_junction_records} "
            f"plane_X_on_cap={self.plane_x_on_cap}; R6 volume_error={self.r6_volume_error:.3e} "
            f"ok={self.r6_ok}; R7 attachment_tree={self.r7_tree} (contacts {self.contacts})"
        )


def signed_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    t = vertices[faces]
    return float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0)


def is_closed_manifold(vertices: np.ndarray, faces: np.ndarray) -> tuple[bool, bool, str]:
    """(closed & consistently wound & positive volume, single piece, reason)."""
    try:
        twin = twin_halfedges(faces, len(vertices))
    except ValueError as exc:
        return False, False, str(exc)
    if (twin < 0).any():
        return False, False, f"{int((twin < 0).sum())} open edges"
    n, _ = connected_components(face_adjacency_matrix(twin), directed=False)
    vol = signed_volume(vertices, faces)
    if not np.isfinite(vol) or vol <= 0:
        return False, n == 1, f"volume {vol:.6g} not positive"
    return True, n == 1, ""


def point_in_polygon_2d(pt: np.ndarray, poly: np.ndarray) -> bool:
    x, y = pt
    xs, ys = poly[:, 0], poly[:, 1]
    xn, yn = np.roll(xs, -1), np.roll(ys, -1)
    cond = (ys > y) != (yn > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xint = xs + (y - ys) * (xn - xs) / (yn - ys)
    return bool(np.count_nonzero(cond & (x < xint)) % 2 == 1)


def check_partition(
    part_meshes: list[tuple[np.ndarray, np.ndarray]],
    cap_ranges: list[dict[int, tuple[int, int]]],
    junction_records: list[dict],
    input_volume: float,
    volume_tolerance: float = 0.005,
) -> CheckReport:
    """Run R3-R7.

    ``part_meshes[i]`` is (vertices, faces) of part i as written; ``cap_ranges[i]``
    maps junction id -> (first face, face count) of that junction's cap in part i.
    """
    rep = CheckReport()
    vols = []
    for i, (v, f) in enumerate(part_meshes):
        closed, single, why = is_closed_manifold(v, f)
        if not closed:
            rep.r3_closed = False
            rep.failures.append(f"R3 part {i}: {why}")
        if not single:
            rep.r3_single_piece = False
            rep.failures.append(f"R3 part {i}: more than one piece")
        vols.append(signed_volume(v, f))
    required = {"id", "parts", "point", "normal", "area", "equivalent_radius", "perimeter", "mode",
                "planarity_rms", "kind"}
    for rec in junction_records:
        jid = rec.get("id")
        if not required.issubset(rec):
            rep.r5_junction_records = False
            rep.failures.append(f"R5 junction {jid}: missing {sorted(required - set(rec))}")
            continue
        p, c = rec["parts"]
        n = np.asarray(rec["normal"], dtype=float)
        if not np.isclose(np.linalg.norm(n), 1.0, atol=1e-6) or rec["area"] <= 0:
            rep.r5_junction_records = False
            rep.failures.append(f"R5 junction {jid}: bad normal or area")
        if not np.isclose(rec["equivalent_radius"], np.sqrt(rec["area"] / np.pi), rtol=1e-9):
            rep.r5_junction_records = False
            rep.failures.append(f"R5 junction {jid}: equivalent_radius != sqrt(area/pi)")
        # R4: identical cap triangles, opposite facing.
        try:
            s0, k0 = cap_ranges[p][jid]
            s1, k1 = cap_ranges[c][jid]
        except KeyError:
            rep.r4_shared_caps = False
            rep.failures.append(f"R4 junction {jid}: cap missing in a part")
            continue
        vp, fp = part_meshes[p]
        vc, fc = part_meshes[c]
        tp = vp[fp[s0 : s0 + k0]]
        tc = vc[fc[s1 : s1 + k1]][:, ::-1]
        if k0 != k1 or not np.array_equal(tp, tc):
            rep.r4_shared_caps = False
            rep.failures.append(f"R4 junction {jid}: caps differ between parts {p} and {c}")
            continue
        # Cap normal (out of the parent) must match the recorded normal.
        cr = np.cross(tp[:, 1] - tp[:, 0], tp[:, 2] - tp[:, 0]).sum(0)
        if np.dot(cr, n) <= 0:
            rep.r5_junction_records = False
            rep.failures.append(f"R5 junction {jid}: normal does not point from parent into child")
        if rec["mode"] == "plane":
            x = np.asarray(rec["point"], dtype=float)
            pts = tp.reshape(-1, 3)
            scale = max(1e-12, float(np.ptp(pts, axis=0).max()))
            if np.abs((pts - x) @ n).max() > 1e-6 * scale:
                rep.plane_x_on_cap = False
                rep.failures.append(f"plane junction {jid}: cap or X not in one plane")
            else:
                from .polygon import plane_basis

                u, w = plane_basis(n)
                inside = False
                for tri in tp:
                    t2 = np.stack([(tri - x) @ u, (tri - x) @ w], 1)
                    if point_in_polygon_2d(np.zeros(2), t2) or np.allclose(t2, 0):
                        inside = True
                        break
                if not inside:
                    rep.plane_x_on_cap = False
                    rep.failures.append(f"plane junction {jid}: X lies outside its cap")
    total = float(np.sum(vols))
    rep.r6_volume_error = abs(total - input_volume) / abs(input_volume)
    rep.r6_ok = rep.r6_volume_error <= volume_tolerance
    if not rep.r6_ok:
        rep.failures.append(f"R6 volume error {rep.r6_volume_error:.3%}")
    # R7: the attachment junctions form a tree rooted at the soma; contacts are extra.
    n_parts = len(part_meshes)
    edges = [tuple(r["parts"]) for r in junction_records if r.get("kind", "attachment") == "attachment"]
    rep.contacts = sum(r.get("kind") == "contact" for r in junction_records)
    if len(edges) != n_parts - 1:
        rep.r7_tree = False
        rep.failures.append(f"R7: {len(edges)} attachment junctions for {n_parts} parts")
    adj: dict[int, list[int]] = {i: [] for i in range(n_parts)}
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    seen = {0}
    dq = deque([0])
    while dq:
        x = dq.popleft()
        for y in adj[x]:
            if y not in seen:
                seen.add(y)
                dq.append(y)
    if len(seen) != n_parts:
        rep.r7_tree = False
        rep.failures.append("R7: attachment junctions do not connect every part to the soma")
    return rep


def check_output_dir(out_dir, volume_tolerance: float = 0.005) -> CheckReport:
    """Re-run R3-R7 on a saved partition, reading the files back from disk."""
    import json
    from pathlib import Path

    import trimesh

    out = Path(out_dir)
    parts = json.loads((out / "parts.json").read_text())
    junctions = json.loads((out / "junctions.json").read_text())["junctions"]
    meshes, caps = [], []
    for rec in sorted(parts["parts"], key=lambda r: r["id"]):
        m = trimesh.load(out / rec["file"], process=False)
        meshes.append((np.asarray(m.vertices), np.asarray(m.faces)))
        caps.append({c["junction"]: (c["first_face"], c["face_count"]) for c in rec["caps"]})
    return check_partition(meshes, caps, junctions, parts["input_volume"], volume_tolerance)
