"""Plane cuts: move a parent/child boundary onto a flat cross-section.

For one junction:

1. Fit a plane to its boundary loop (centroid + smallest PCA axis), oriented
   from parent into child.
2. Work only in a *band*: parent/child faces whose centroid lies within
   ``band`` loop radii of the loop centroid.  Everything outside keeps its label.
3. Trace the plane's cross-section through the band faces and keep the closed
   curve that separates the parent's side from the child's (closest to the old
   loop if several do).
4. Split the triangles the curve crosses (new vertices lie on existing edges,
   so the surface is unchanged) and relabel the band by flood fill from both
   sides.

The cut is rejected, and the junction falls back to edge mode, if the
cross-section is not one simple closed curve, the changes would touch a third
part or another loop of the same pair ("it would hit another branch"), a side
would not stay in one piece, or a part's volume would not stay positive.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np

from .polygon import fit_plane, newell_normal, plane_basis, polygon_is_simple_2d


class PlaneCutRejected(Exception):
    pass


@dataclass
class PlaneCutResult:
    normal: np.ndarray  # unit, parent -> child
    loop_vertices: np.ndarray  # vertex ids of the new (flat) loop
    faces_split: int
    faces_relabelled: int


def _tri_vol(v, f):
    t = v[f]
    return np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6.0


def _fan_volume(pts: np.ndarray) -> float:
    """Signed-volume contribution of a loop closed by a fan from its centroid,
    for the side whose faces run *against* the loop (loop in parent's direction
    -> this is the parent's cap contribution)."""
    c = pts.mean(0)
    a = pts
    b = np.roll(pts, -1, axis=0)
    # cap triangles (c, b, a): reversed loop direction
    return float(np.einsum("ij,ij->i", np.broadcast_to(c, a.shape), np.cross(b, a)).sum() / 6.0)


DEFAULT_OFFSETS = (0.0, 0.25, 0.5, 1.0, 1.5, -0.25, -0.5)
SNAP = 1e-3  # snap distance, in mean loop edge lengths
MAX_VOLUME_CHANGE = 0.25  # a plane cut may change either part's volume by at most 25% ...
MIN_CAP_AREA_RATIO = 0.25  # ... and may not give a cap under 1/4 of the smallest cross-section seen at earlier offsets


def plane_cut(state, parent: int, child: int, loop_vertices: np.ndarray, band: float = 2.0,
              part_volumes: dict | None = None, offsets=DEFAULT_OFFSETS,
              reference_volumes: dict | None = None) -> PlaneCutResult:
    """Apply a plane cut to ``state`` in place, or raise ``PlaneCutRejected``.

    ``loop_vertices`` are the current loop's vertex ids in the parent's direction.
    The plane is fitted to the loop; if no clean cross-section is found there it
    is slid along its normal by ``offsets`` (in loop radii; positive = into the
    child, e.g. up a spine neck).  ``part_volumes`` (optional) maps part ->
    current closed volume and is updated when the cut is applied.

    Locality guards (need ``part_volumes``): a cut is rejected if either part's
    volume would end up more than ``MAX_VOLUME_CHANGE`` away from its reference
    volume (``reference_volumes``, default: the volumes before this cut; the
    pipeline passes the edge-mode volumes, so the limit holds over all of a
    part's cuts), or if the flat cap's area is below ``MIN_CAP_AREA_RATIO`` of
    the smallest closed separating cross-section found at the offsets tried
    before it (whatever rejected those).  The reference is not the old edge
    loop: a loop on a spine's flared foot can be 5x the neck's section, and the
    neck cut is the one wanted.  Both guards catch a plane that slid past a
    neck towards a tip.  A rejected offset makes the next one be tried.
    """
    V = state.vertices
    lv = np.asarray(loop_vertices, dtype=np.int64)
    pts = V[lv]
    area_vec = newell_normal(pts)  # parent's loop direction -> points into the parent
    fit = fit_plane(pts, orient_like=-area_vec)
    radius = float(np.linalg.norm(pts - fit.centroid, axis=1).max())
    reasons = []
    sections: list[float] = []  # areas of the separating cross-sections found so far
    for off in offsets:
        c = fit.centroid + off * radius * fit.normal
        try:
            return _cut_at(state, parent, child, lv, pts, c, fit.normal, band * radius, part_volumes,
                           reference_volumes, sections)
        except PlaneCutRejected as exc:
            reasons.append(str(exc))
    raise PlaneCutRejected(reasons[0] if len(set(reasons)) == 1 else "; ".join(dict.fromkeys(reasons)))


def _cut_at(state, parent, child, lv, pts, c, n, rho, part_volumes, reference_volumes=None,
            sections: list | None = None) -> PlaneCutResult:
    V = state.vertices
    F = state.faces
    L = state.labels

    # ---- local neighbourhood: a thin slab around the plane ---------------------
    # The boundary only moves between the old loop and the plane's cross-section,
    # so the band is the parent/child faces within the loop's own distance from
    # the plane (plus a margin) and within ``rho`` of the centre.  Everything
    # outside must already lie on its own side; ``try_cycle`` checks that.
    mean_edge = float(np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1).mean())
    s_v = (V - c) @ n
    h = float(np.abs(s_v[lv]).max()) + 2.0 * mean_edge
    in_v = (np.abs(s_v) <= h) & (np.linalg.norm(V - c, axis=1) < rho)
    cand = np.flatnonzero(in_v[F].any(axis=1))
    cs = s_v[F[cand]].mean(axis=1)
    cd = np.linalg.norm(V[F[cand]].mean(axis=1) - c, axis=1)
    band_faces = cand[((L[cand] == parent) | (L[cand] == child)) & (np.abs(cs) <= h) & (cd < rho)]
    if len(band_faces) == 0:
        raise PlaneCutRejected("no faces near the loop")
    ring_v = np.zeros(len(V), dtype=bool)
    ring_v[F[band_faces]] = True
    near = np.flatnonzero(ring_v[F].any(axis=1))  # band + every face touching it
    nf = F[near]
    # local edge -> faces map over the near set
    he_src = nf.reshape(-1)
    he_tgt = nf[:, [1, 2, 0]].reshape(-1)
    he_face = np.repeat(near, 3)
    ekey = np.minimum(he_src, he_tgt) * np.int64(len(V)) + np.maximum(he_src, he_tgt)
    edge_faces: dict[int, list[int]] = defaultdict(list)
    for k, f in zip(ekey.tolist(), he_face.tolist()):
        edge_faces[k].append(f)
    nv = np.int64(len(V))

    def ek(u, v):
        return int(min(u, v) * nv + max(u, v))

    # ---- signed distances, snapped ---------------------------------------------
    bverts = np.unique(F[band_faces])
    s_all = s_v[bverts]
    tol = SNAP * mean_edge
    s_all = np.where(np.abs(s_all) < tol, 0.0, s_all)
    sval = dict(zip(bverts.tolist(), s_all.tolist()))
    # A crossing point that would land within ``tol`` of an edge endpoint snaps that
    # endpoint onto the plane instead: otherwise the new vertex nearly coincides
    # with the old one and the loop can (numerically) touch itself.
    bf = F[band_faces]
    eu = bf.reshape(-1)
    ew = bf[:, [1, 2, 0]].reshape(-1)
    su = np.array([sval[x] for x in eu.tolist()])
    sw = np.array([sval[x] for x in ew.tolist()])
    cross = su * sw < 0
    if cross.any():
        t = su[cross] / (su[cross] - sw[cross])
        length = np.linalg.norm(V[ew[cross]] - V[eu[cross]], axis=1)
        for x in eu[cross][t * length < tol].tolist():
            sval[x] = 0.0
        for x in ew[cross][(1.0 - t) * length < tol].tolist():
            sval[x] = 0.0

    def sg(v):
        x = sval[v]
        return 0 if x == 0.0 else (1 if x > 0 else -1)

    band_set = set(band_faces.tolist())
    # ---- level-set segments ------------------------------------------------------
    # node: ("v", vid) for an on-plane vertex, ("e", key) for a crossed edge
    seg_of_face: dict[int, tuple] = {}
    on_plane_edges: dict[int, list[int]] = defaultdict(list)
    for f in band_faces.tolist():
        a, b, cc = F[f].tolist()
        sa, sb, sc = sg(a), sg(b), sg(cc)
        if sa == sb == sc == 0:
            raise PlaneCutRejected("a face lies in the cut plane")
        nodes = []
        for u, su in ((a, sa), (b, sb), (cc, sc)):
            if su == 0:
                nodes.append(("v", u))
        for (u, su), (v, sv) in (((a, sa), (b, sb)), ((b, sb), (cc, sc)), ((cc, sc), (a, sa))):
            if su * sv < 0:
                nodes.append(("e", ek(u, v)))
        zeros = [x for x in nodes if x[0] == "v"]
        if len(nodes) == 2 and len(zeros) == 2:
            on_plane_edges[ek(zeros[0][1], zeros[1][1])].append(f)
        elif len(nodes) == 2:
            seg_of_face[f] = (nodes[0], nodes[1])
        elif len(nodes) > 2:
            raise PlaneCutRejected("degenerate plane crossing")
    plane_edge_seg: dict[int, tuple] = {}
    for key, fs in on_plane_edges.items():
        allf = edge_faces.get(key, [])
        if len(allf) != 2 or any(x not in band_set for x in allf):
            continue
        thirds = []
        for f in allf:
            third = [v for v in F[f].tolist() if sval.get(v, 1.0) != 0.0]
            thirds.append(sg(third[0]) if third else 0)
        if thirds[0] * thirds[1] < 0:
            u, v = int(key // nv), int(key % nv)
            plane_edge_seg[key] = (("v", u), ("v", v))
    # graph of nodes
    adj: dict[tuple, list] = defaultdict(list)
    segs = [(a, b, ("f", f)) for f, (a, b) in seg_of_face.items()] + [
        (a, b, ("pe", k)) for k, (a, b) in plane_edge_seg.items()
    ]
    for a, b, tag in segs:
        adj[a].append((b, tag))
        adj[b].append((a, tag))
    # crossed edges whose faces leave the band make open curves: mark nodes as open
    open_nodes = set()
    for node in adj:
        if node[0] == "e":
            fs = edge_faces.get(node[1], [])
            if len(fs) != 2 or any(x not in band_set for x in fs):
                open_nodes.add(node)
    # components that are simple closed cycles
    seen = set()
    cycles = []
    for start in adj:
        if start in seen:
            continue
        comp, dq = [start], deque([start])
        seen.add(start)
        while dq:
            x = dq.popleft()
            for y, _ in adj[x]:
                if y not in seen:
                    seen.add(y)
                    comp.append(y)
                    dq.append(y)
        if any(len(adj[x]) != 2 for x in comp) or any(x in open_nodes for x in comp):
            continue
        # walk the cycle: leave each node by the segment we did not arrive on
        order, tags = [comp[0]], []
        cur, came = comp[0], None
        while True:
            y, t = next((y, t) for y, t in adj[cur] if t != came)
            tags.append(t)
            if y == comp[0]:
                break
            order.append(y)
            cur, came = y, t
        if len(order) != len(comp):
            continue
        cycles.append((order, tags))
    if not cycles:
        raise PlaneCutRejected("the plane's cross-section is not a closed loop near the cut")

    def node_pos(node):
        if node[0] == "v":
            return V[node[1]]
        u, v = int(node[1] // nv), int(node[1] % nv)
        su, sv = (V[u] - c) @ n, (V[v] - c) @ n
        t = su / (su - sv)
        return V[u] + t * (V[v] - V[u])

    # ---- choose the separating cycle ----------------------------------------------
    parent_seed_faces = [f for f in near.tolist() if f not in band_set and L[f] == parent]
    child_seed_faces = [f for f in near.tolist() if f not in band_set and L[f] == child]

    def try_cycle(order, tags):
        cyc_faces = {t[1] for t in tags if t[0] == "f"}
        blocked_edges = {t[1] for t in tags if t[0] == "pe"}
        cyc_nodes = set(order)
        # pieces: (face, side) for crossed faces; (face, 0) for whole faces
        def side_of_vertex(v):
            return sg(v) if v in sval else None

        piece_adj: dict[tuple, list] = defaultdict(list)

        def piece_for(f, u, v):
            """Piece of band face f that touches its edge (u, v)."""
            if f not in cyc_faces:
                return (f, 0)
            su, sv = side_of_vertex(u), side_of_vertex(v)
            side = su if su != 0 else sv
            return (f, side)

        for f in band_faces.tolist():
            fv = F[f].tolist()
            for k in range(3):
                u, v = fv[k], fv[(k + 1) % 3]
                key = ek(u, v)
                if key in blocked_edges:
                    continue
                for g in edge_faces.get(key, []):
                    if g == f:
                        continue
                    if g in band_set:
                        if L[g] not in (parent, child):
                            continue
                        if ("e", key) in cyc_nodes:
                            # crossed edge: connect like sides
                            for side in (-1, 1):
                                piece_adj[(f, side)].append((g, side))
                        else:
                            piece_adj[piece_for(f, u, v)].append(piece_for(g, u, v))
                    else:
                        piece_adj[piece_for(f, u, v)].append(("out", g))
        # flood fill from the outside parent faces
        def fill(seeds):
            got = set(seeds)
            dq = deque(seeds)
            while dq:
                x = dq.popleft()
                for y in piece_adj.get(x, []):
                    if y[0] == "out":
                        continue
                    if y not in got:
                        got.add(y)
                        dq.append(y)
            return got

        def seeds_from(outside, label, extreme):
            seeds = []
            out = set(outside)
            for x, ys in piece_adj.items():
                if any(y[0] == "out" and y[1] in out for y in ys):
                    seeds.append(x)
            if not seeds:
                # whole side inside the band: start from the extreme face of that part
                cand = [f for f in band_faces.tolist() if L[f] == label]
                if not cand:
                    return []
                vals = [((V[F[f]].mean(0) - c) @ n) for f in cand]
                f = cand[int(np.argmax(vals) if extreme > 0 else np.argmin(vals))]
                seeds = [(f, 0)] if f not in cyc_faces else [(f, int(extreme))]
            return seeds

        ps = seeds_from(parent_seed_faces, parent, -1)
        cs = seeds_from(child_seed_faces, child, +1)
        if not ps or not cs:
            return None
        par = fill(ps)
        if any(x in par for x in cs):
            return None
        chi = fill(cs)
        all_pieces = set(piece_adj.keys())
        for f in band_faces.tolist():
            if f in cyc_faces:
                all_pieces.update({(f, -1), (f, 1)})
            else:
                all_pieces.add((f, 0))
        if par | chi != all_pieces or par & chi:
            return None
        # outside faces adjacent to band pieces must agree with their labels
        for x, ys in piece_adj.items():
            for y in ys:
                if y[0] == "out":
                    want_parent = L[y[1]] == parent
                    if (x in par) != want_parent:
                        return None
        return par, chi, cyc_faces

    best = None
    for order, tags in sorted(cycles, key=lambda ot: np.linalg.norm(
            np.mean([node_pos(x) for x in ot[0]], axis=0) - c)):
        res = try_cycle(order, tags)
        if res is not None:
            best = (order, tags, *res)
            break
    if best is None:
        raise PlaneCutRejected("no cross-section loop separates the parent from the child")
    order, tags, par, chi, cyc_faces = best

    # ---- safety: changes must stay away from other boundaries -----------------------
    changed_faces = {f for f in band_faces.tolist()
                     if f in cyc_faces or ((f, 0) in par) != (L[f] == parent)}
    if changed_faces:
        cv = set(np.unique(F[list(changed_faces)]).tolist())
        third = near[(L[near] != parent) & (L[near] != child)]
        if third.size and cv & set(np.unique(F[third]).tolist()):
            raise PlaneCutRejected("the cut would reach another part")
        # other loops between the same two parts
        pc = near[(L[near] == parent)]
        other_loop_v = set()
        for f in pc.tolist():
            fv = F[f].tolist()
            for k in range(3):
                u, v = fv[k], fv[(k + 1) % 3]
                for g in edge_faces.get(ek(u, v), []):
                    if g != f and L[g] == child:
                        other_loop_v.update((u, v))
        other_loop_v -= set(lv.tolist())
        if cv & other_loop_v:
            raise PlaneCutRejected("the cut would reach another loop between the same parts")

    # ---- new geometry ------------------------------------------------------------------
    cyc_pts = np.array([node_pos(x) for x in order])
    u_, w_ = plane_basis(n)
    p2 = np.stack([(cyc_pts - c) @ u_, (cyc_pts - c) @ w_], axis=1)
    if not polygon_is_simple_2d(p2):
        raise PlaneCutRejected("the cross-section is not a simple polygon")
    new_area = 0.5 * float(np.linalg.norm(newell_normal(cyc_pts)))
    if sections is not None:
        smallest = min(sections) if sections else None
        sections.append(new_area)
        if smallest and new_area < MIN_CAP_AREA_RATIO * smallest:
            raise PlaneCutRejected(
                f"the flat cap would be {new_area / smallest:.0%} of the smallest cross-section at an earlier "
                f"offset (limit {MIN_CAP_AREA_RATIO:.0%}): the plane slid too far into a part")
    if len(np.unique(np.round(cyc_pts, 12), axis=0)) != len(cyc_pts):
        raise PlaneCutRejected("the new loop would touch itself (two loop points coincide)")
    new_ids = {}
    new_pts = []
    for x in order:
        if x[0] == "e":
            new_ids[x] = len(V) + len(new_pts)
            new_pts.append(node_pos(x))
        else:
            new_ids[x] = x[1]
    loop_ids = np.array([new_ids[x] for x in order], dtype=np.int64)

    new_faces, new_labels, new_origin = [], [], []
    for f in cyc_faces:
        fv = F[f].tolist()
        poly = []  # (vertex id, side)
        for k in range(3):
            u, v = fv[k], fv[(k + 1) % 3]
            poly.append((u, sg(u)))
            if sg(u) * sg(v) < 0:
                node = ("e", ek(u, v))
                poly.append((new_ids[node], 0))
        cut_idx = [i for i, (_, sd) in enumerate(poly) if sd == 0]
        if len(cut_idx) != 2:
            raise PlaneCutRejected("unexpected face split")
        i, j = cut_idx
        pieces = [poly[i : j + 1], poly[j:] + poly[: i + 1]]
        for piece in pieces:
            side = next(sd for _, sd in piece if sd != 0)
            lab = parent if (f, side) in par else child
            ids = [vid for vid, _ in piece]
            for t in range(1, len(ids) - 1):
                new_faces.append((ids[0], ids[t], ids[t + 1]))
                new_labels.append(lab)
                new_origin.append(state.origin[f])

    # ---- volume check (local) ------------------------------------------------------------
    allV = np.vstack([V, np.asarray(new_pts).reshape(-1, 3)]) if new_pts else V
    relabel = {f: (parent if (f, 0) in par else child) for f in band_faces.tolist() if f not in cyc_faces}
    if part_volumes is not None:
        old_child = np.array([f for f in band_faces.tolist() if L[f] == child], dtype=np.int64)
        new_child_whole = np.array([f for f, lab in relabel.items() if lab == child], dtype=np.int64)
        nf_arr = np.asarray(new_faces, dtype=np.int64).reshape(-1, 3)
        nl_arr = np.asarray(new_labels)
        dv_child = (
            _tri_vol(allV, F[new_child_whole]).sum() if len(new_child_whole) else 0.0
        ) - (_tri_vol(V, F[old_child]).sum() if len(old_child) else 0.0)
        if len(nf_arr):
            dv_child += _tri_vol(allV, nf_arr[nl_arr == child]).sum()
        # caps: child's cap runs with the parent's loop direction; parent's against it
        old_cap_child = -_fan_volume(pts)
        new_loop_parent_dir = _parent_direction(allV, loop_ids, n)
        new_cap_child = -_fan_volume(allV[new_loop_parent_dir])
        dv_child += new_cap_child - old_cap_child
        vc = part_volumes[child] + dv_child
        vp = part_volumes[parent] - dv_child
        if vc <= 0 or vp <= 0:
            raise PlaneCutRejected("volume check failed")
        ref = reference_volumes if reference_volumes is not None else part_volumes
        for part, new in ((child, vc), (parent, vp)):
            base = ref.get(part, 0.0)
            if base > 0 and abs(new - base) > MAX_VOLUME_CHANGE * base:
                who = "child" if part == child else "parent"
                raise PlaneCutRejected(
                    f"the plane cut would change the {who}'s volume by {(new - base) / base:+.0%} "
                    f"(limit {MAX_VOLUME_CHANGE:.0%})")

    _check_new_boundary(F, L, near, cyc_faces, relabel, new_faces, new_labels, parent, child, loop_ids, lv,
                        band_faces)
    _check_pins(state, near, cyc_faces, relabel, par, parent, child, c, n)
    # Snapped loop vertices are moved onto the plane, so the cap is exactly flat.
    # They move by less than SNAP mean edges; one shared with a third part is not
    # moved (it could bend that part's earlier flat cap), so the cut is rejected.
    snapped = [x[1] for x in order if x[0] == "v" and s_v[x[1]] != 0.0]
    if snapped:
        third_v = set(np.unique(F[near[(L[near] != parent) & (L[near] != child)]]).tolist())
        if third_v & set(snapped):
            raise PlaneCutRejected("a snapped loop vertex is shared with another part")
    if part_volumes is not None:
        part_volumes[child], part_volumes[parent] = vc, vp
    moved = sum(1 for f, lab in relabel.items() if lab != L[f])
    # ---- commit ----------------------------------------------------------------------------
    if snapped:
        sn = np.asarray(snapped, dtype=np.int64)
        state.vertices[sn] -= np.outer((state.vertices[sn] - c) @ n, n)
    if new_pts:
        state.add_vertices(np.asarray(new_pts))
    for f, lab in relabel.items():
        state.labels[f] = lab
    keep = np.ones(len(F), dtype=bool)
    keep[list(cyc_faces)] = False
    if new_faces:
        state.faces = np.vstack([F[keep], np.asarray(new_faces, dtype=np.int64)])
        state.labels = np.concatenate([state.labels[keep], np.asarray(new_labels, dtype=np.int64)])
        state.origin = np.concatenate([state.origin[keep], np.asarray(new_origin, dtype=np.int64)])
    state.invalidate()
    return PlaneCutResult(normal=n, loop_vertices=loop_ids, faces_split=len(cyc_faces),
                          faces_relabelled=moved)


def _check_new_boundary(F, L, near, cyc_faces, relabel, new_faces, new_labels, parent, child, loop_ids, lv,
                        band_faces):
    """Before committing: after the cut, the parent/child boundary near the cut must
    be exactly the new loop, as one simple cycle (S-3).  Faces outside ``near``
    keep their labels, so the old loop must lie on band faces for this to hold."""
    band_v = set(np.unique(F[band_faces]).tolist())
    if not set(lv.tolist()) <= band_v:
        raise PlaneCutRejected("the old loop leaves the band")
    faces, labels = [], []
    for f in near.tolist():
        if f in cyc_faces:
            continue
        faces.append(F[f])
        labels.append(relabel.get(f, L[f]))
    faces.extend(new_faces)
    labels.extend(new_labels)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    labels = np.asarray(labels)
    src = faces.reshape(-1)
    tgt = faces[:, [1, 2, 0]].reshape(-1)
    lab = np.repeat(labels, 3)
    owner = {}
    for a, b, l_ in zip(src.tolist(), tgt.tolist(), lab.tolist()):
        owner[(a, b)] = l_
    succ = {}
    for (a, b), l_ in owner.items():
        if l_ == parent and owner.get((b, a)) == child:
            if a in succ:
                raise PlaneCutRejected("the new boundary would pinch (a vertex used twice)")
            succ[a] = b
    want = set(loop_ids.tolist())
    if set(succ) != want:
        raise PlaneCutRejected("the new boundary is not just the flat loop")
    start = int(loop_ids[0])
    x, steps = start, 0
    while True:
        x = succ[x]
        steps += 1
        if x == start or steps > len(succ):
            break
    if steps != len(succ):
        raise PlaneCutRejected("the new boundary splits into several loops")


def _check_pins(state, near, cyc_faces, relabel, par, parent, child, c, n):
    """D-21: an annotated point must stay on its section's part.  ``state.pins`` (optional)
    holds the points' surface spots and required parts; a cut that would move the spot
    of one to the other part is rejected (the junction then falls back to edge mode)."""
    pins = getattr(state, "pins", None)
    if pins is None:
        return
    pos, want = pins
    mine = np.flatnonzero((want == parent) | (want == child))
    if len(mine) == 0:
        return
    from .points import _closest_on_triangles

    V, F, L = state.vertices, state.faces, state.labels
    lo, hi = V[F[near]].min(axis=(0, 1)), V[F[near]].max(axis=(0, 1))
    eps = 1e-6 * float(np.ptp(V, axis=0).max())
    inside = np.all((pos[mine] >= lo - eps) & (pos[mine] <= hi + eps), axis=1)
    for i in mine[inside].tolist():
        p = pos[i]
        q = _closest_on_triangles(np.repeat(p[None], len(near), 0), V[F[near, 0]], V[F[near, 1]], V[F[near, 2]])
        d = np.linalg.norm(q - p, axis=1)
        on = near[d <= d.min() + eps]
        if d.min() > 10 * eps:
            continue  # the spot lies on a face outside this cut's neighbourhood
        sides = []
        for f in on.tolist():
            if f in cyc_faces:
                s = float((p - c) @ n)
                sides += [parent if (f, sd) in par else child for sd in ((1, -1) if s == 0 else (1 if s > 0 else -1,))]
            else:
                sides.append(relabel.get(f, L[f]))
        if want[i] not in sides:
            raise PlaneCutRejected("the cut would move an annotated point to the other part")


def _parent_direction(V, loop_ids, n):
    """Order loop ids so the loop runs in the parent's direction (area vector against n)."""
    if np.dot(newell_normal(V[loop_ids]), n) > 0:
        return loop_ids[::-1]
    return loop_ids
