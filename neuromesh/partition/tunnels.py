"""D-34: every tunnel in a soma or dendrite part goes into a spine.

Tunnels (genus > 0) belong in spines only (D-9).  After the part graph is built (and guided by the
points, D-21), each tunnel left in a soma/dendrite part P is handed to a spine, one at a time:

1. Seeds: each junction loop between P and a spine, and each spot where a ball of P's surface holds
   a tunnel (``locate_tunnels``).  From each seed a patch grows over P's surface (shortest path
   between face centres) to the smallest size at which handing it away takes exactly one tunnel out
   of P and leaves P one piece.  The patch is judged as it will be cut: small pieces of P it cuts
   off go with it, and its boundary is smoothed as the part graph smooths it.  A patch has at least
   the smallest part's face count and never takes more than half the part, and a new spine must close into a positive volume with the caps the
   output may use.  Seeds inside a tunnel's ball let a narrow band around a thin neck of
   the handle win over a wide patch of the thick surface around it.
2. The smallest patch over all seeds wins.  If it touches a spine part it joins that spine (the one
   it shares the most edges with); otherwise it becomes a new spine part ("spine H<n>", H for hole).
3. A patch holding a used point (D-21) of a section other than its new part's is never taken; the
   tunnel stays, with that reason, when every patch that removes it holds such a point.

The caller rebuilds the part graph from the new labels and checks the result.  No thickness score,
no reach limit, no skeleton.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from .merge import SPINE, PartGraph, _tet_volume, patch_genus
from .polygon import triangulate_loop
from .topology import NonSimpleLoopError, boundary_loops

SPOT_SEEDS = 24  # faces in a tunnel's ball a patch is grown from (with the face nearest its centre)
HOLE_PREFIX = "spine H"  # section name of a new spine part made from a tunnel, numbered by part id


@dataclass
class Move:
    """One patch taken out of a soma/dendrite part (part ids of the graph it was found on)."""

    part: int
    target: int  # the spine it joins; a new part id (past the graph's parts) for a new spine
    faces: np.ndarray  # input face ids
    new: bool  # True: a new spine part


@dataclass
class TunnelResult:
    labels: np.ndarray  # part id per input face after the moves; new spines numbered after the graph's parts
    moves: list[Move] = field(default_factory=list)
    tunnels: dict[int, int] = field(default_factory=dict)  # part -> genus before
    left: dict[int, list[str]] = field(default_factory=dict)  # part -> why each tunnel left there stayed


def locate_tunnels(vertices: np.ndarray, faces: np.ndarray, *, genus: int | None = None,
                   candidates: int = 600, seed: int = 0) -> list[tuple[np.ndarray, float]]:
    """Where the tunnels (handles) of a part are: up to ``genus`` (centre, radius) spots.

    A spot is the centre of a ball whose crop of the surface (the faces with their centre inside)
    already has genus > 0, so the handle lies within it.  Balls are tried around ``candidates``
    random face centres with radii doubling from four mean edge lengths up to the part's size;
    the smallest hits win, and spots closer than 1.5 radii to a chosen one are dropped as the
    same tunnel.  ``genus`` defaults to the part's own genus.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    g = patch_genus(f) if genus is None else int(genus)
    if g <= 0 or len(f) == 0:
        return []
    centres = v[f].mean(axis=1)
    tree = cKDTree(centres)
    edge = float(np.linalg.norm(v[f[:, 0]] - v[f[:, 1]], axis=1).mean())
    size = float(np.linalg.norm(v.max(0) - v.min(0)))
    radii = [4.0 * edge]
    while radii[-1] < size:
        radii.append(radii[-1] * 2.0)
    rng = np.random.default_rng(seed)
    cand = rng.choice(len(f), size=min(candidates, len(f)), replace=False)
    hits: list[tuple[float, np.ndarray]] = []
    for r in radii:
        for c in cand:
            idx = tree.query_ball_point(centres[c], r)
            if len(idx) >= 8 and patch_genus(f[idx]) > 0:
                hits.append((r, centres[c]))
        if len(hits) >= 3 * g:
            break
    spots: list[tuple[np.ndarray, float]] = []
    for r, c in sorted(hits, key=lambda h: h[0]):
        if all(np.linalg.norm(c - s) > 1.5 * max(r, sr) for s, sr in spots):
            spots.append((c, r))
        if len(spots) >= g:
            break
    return spots


class _Patch:
    """Genus and edge-connected piece count of subsets of one face set, fast enough to call often.

    Same counting as ``merge.patch_genus`` (pinched vertices split into fans), with the edge and
    corner structure built once."""

    def __init__(self, faces: np.ndarray):
        f = np.asarray(faces, dtype=np.int64)
        nf = len(f)
        self.nf = nf
        corner = np.arange(3 * nf)
        self.nxt = corner - corner % 3 + (corner % 3 + 1) % 3
        vv = f.reshape(-1)
        key = np.sort(np.stack([vv[corner], vv[self.nxt]], 1), axis=1)
        _, eid = np.unique(key, axis=0, return_inverse=True)
        self.eid = eid.reshape(-1)
        self.n_edges = int(self.eid.max()) + 1 if nf else 0
        order = np.argsort(self.eid, kind="stable")
        same = np.flatnonzero(self.eid[order][:-1] == self.eid[order][1:])
        self.h1, self.h2 = order[same], order[same + 1]  # the two halfedges of each interior edge
        nb = np.full(3 * nf, -1, dtype=np.int64)  # face across each halfedge, -1 outside the set
        nb[self.h1], nb[self.h2] = self.h2 // 3, self.h1 // 3
        self.nb = nb.reshape(-1, 3)

    def main_piece(self, keep: np.ndarray) -> np.ndarray:
        """The largest edge-connected piece of the faces where ``keep`` is True (by face count)."""
        if not keep.any():
            return keep
        both = keep[self.h1 // 3] & keep[self.h2 // 3]
        g = sp.coo_matrix((np.ones(int(both.sum())), (self.h1[both] // 3, self.h2[both] // 3)), shape=(self.nf,) * 2)
        _, comp = connected_components(g, directed=False)
        big = np.bincount(comp[keep]).argmax()
        return keep & (comp == big)

    def count(self, keep: np.ndarray) -> tuple[int, int]:
        """(genus, pieces) of the faces where ``keep`` is True."""
        return self.count_loops(keep)[:2]

    def count_loops(self, keep: np.ndarray) -> tuple[int, int, int]:
        """(genus, pieces, boundary loops) of the faces where ``keep`` is True."""
        keep = np.asarray(keep, dtype=bool)
        nk = int(keep.sum())
        if nk == 0:
            return 0, 0, 0
        n3 = 3 * self.nf
        hk = np.repeat(keep, 3)
        both = keep[self.h1 // 3] & keep[self.h2 // 3]
        h1, h2 = self.h1[both], self.h2[both]
        cnt = np.bincount(self.eid[hk], minlength=self.n_edges)
        n_edges = int((cnt > 0).sum())
        g = sp.coo_matrix((np.ones(2 * len(h1)), (np.concatenate([h1, self.nxt[h1]]),
                                                  np.concatenate([self.nxt[h2], h2]))), shape=(n3, n3))
        n_cls, cls = connected_components(g, directed=False)
        n_split = n_cls - (n3 - 3 * nk)  # dropped corners are isolated nodes
        g = sp.coo_matrix((np.ones(len(h1)), (h1 // 3, h2 // 3)), shape=(self.nf, self.nf))
        pieces = connected_components(g, directed=False)[0] - (self.nf - nk)
        chi = n_split - n_edges + nk
        bnd = np.flatnonzero(hk & (cnt[self.eid] == 1))
        loops = 0
        if len(bnd):
            a, b = cls[bnd], cls[self.nxt[bnd]]
            on = np.unique(np.concatenate([a, b]))
            m = len(on)
            g = sp.coo_matrix((np.ones(len(a)), (np.searchsorted(on, a), np.searchsorted(on, b))), shape=(m, m))
            loops = connected_components(g, directed=False)[0]
        return int(round((2 * pieces - chi - loops) / 2)), int(pieces), int(loops)


def move_tunnels(vertices: np.ndarray, faces: np.ndarray, twin: np.ndarray, tree: PartGraph, *,
                 seed_section: np.ndarray | None = None, min_faces: int = 1) -> TunnelResult:
    """Find the patches to move (see the module docstring); ``tree`` is not changed.  A patch has at
    least ``min_faces`` faces, so the rebuilt graph keeps it as a part."""
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    labels = tree.labels.copy()
    kinds = tree.kinds
    out = TunnelResult(labels)
    centres = vertices[faces].mean(axis=1)
    locked = None if seed_section is None else np.asarray(seed_section)
    loops_of: dict[int, list[np.ndarray]] = {}
    for s in tree.junctions:
        for p, q in ((s.parent, s.child), (s.child, s.parent)):
            if kinds[p] != SPINE and kinds[q] == SPINE:
                loops_of.setdefault(p, []).append(s.vertices)
    secs_of = {}  # spine -> sections of its used points
    if locked is not None:
        for q in range(len(kinds)):
            if kinds[q] == SPINE:
                secs_of[q] = set(np.unique(locked[tree.labels == q]).tolist()) - {-1}
    next_id = len(kinds)
    for part in range(len(kinds)):
        if kinds[part] == SPINE:
            continue
        pf = np.flatnonzero(labels == part)
        geo = _Patch(faces[pf])
        keep = np.ones(len(pf), dtype=bool)
        genus, _ = geo.count(keep)
        if genus == 0:
            continue
        out.tunnels[part] = genus
        a, b = pf[geo.h1 // 3], pf[geo.h2 // 3]
        w = np.linalg.norm(centres[a] - centres[b], axis=1)
        la, lb = geo.h1 // 3, geo.h2 // 3
        graph = sp.csr_matrix((np.r_[w, w], (np.r_[la, lb], np.r_[lb, la])), shape=(len(pf),) * 2)
        across = labels[twin[(3 * pf[:, None] + np.arange(3)).reshape(-1)] // 3].reshape(-1, 3)
        across = np.where(geo.nb >= 0, part, across)  # neighbour's part (within the part: itself)
        fixed = None if locked is None else locked[pf] >= 0
        loop_seeds = [np.flatnonzero(np.isin(faces[pf], lv).any(axis=1)) for lv in loops_of.get(part, [])]
        while genus > 0:
            seeds = [s[keep[s]] for s in loop_seeds]
            sub = np.flatnonzero(keep)
            fv = faces[pf[sub]]
            used, inv = np.unique(fv, return_inverse=True)
            spots = locate_tunnels(vertices[used], inv.reshape(-1, 3), genus=genus)
            if spots:
                kd = cKDTree(centres[pf[sub]])
                rng = np.random.default_rng(0)
                for c, r in spots:  # the face nearest the spot, and up to SPOT_SEEDS faces in its ball
                    ball = np.asarray(kd.query_ball_point(c, r), dtype=np.int64)
                    pick = rng.choice(ball, size=min(SPOT_SEEDS, len(ball)), replace=False) if len(ball) else ball
                    seeds += [sub[[i]] for i in [int(kd.query(c)[1])] + sorted(pick.tolist())]
            best, conflict = None, None
            for s in seeds:
                if len(s) == 0:
                    continue
                bound = None if best is None else int(best.sum())
                patch = _smallest(s, keep, genus, geo, graph, across, fixed, bound,
                                  lambda x: _target(x, across, kinds, part), vertices, faces[pf], min_faces)
                if patch is None:
                    continue
                target = _target(patch, across, kinds, part)
                if locked is not None:
                    secs = set(np.unique(locked[pf[patch]]).tolist()) - {-1}
                    allowed = secs_of.get(target, set())
                    if secs - allowed:
                        conflict = sorted(secs - allowed)
                        continue
                if best is None or patch.sum() < best.sum():
                    best, best_target = patch, target
            if best is None:
                if conflict is not None:
                    why = "every patch that removes it holds used points of another section"
                else:
                    why = "no patch removes it alone and leaves the part one piece"
                out.left[part] = [why] * genus
                break
            new = best_target < 0
            if new:
                best_target, next_id = next_id, next_id + 1
            keep &= ~best
            labels[pf[best]] = best_target
            across[np.isin(geo.nb, np.flatnonzero(best))] = best_target
            out.moves.append(Move(part, best_target, pf[best], new))
            genus -= 1
    out.labels = labels
    return out


def _target(patch: np.ndarray, across: np.ndarray, kinds: list[str], part: int) -> int:
    """The spine the patch shares the most edges with (-1: it touches none, so it is a new spine)."""
    nb = across[patch].reshape(-1)
    nb = nb[(nb != part) & (nb >= 0)]
    if len(nb):
        nb = nb[np.array([x >= len(kinds) or kinds[x] == SPINE for x in nb.tolist()])]
    if len(nb) == 0:
        return -1
    return int(np.bincount(nb).argmax())


def _settle(patch: np.ndarray, keep: np.ndarray, geo: _Patch, across: np.ndarray, target: int,
            fixed: np.ndarray | None) -> np.ndarray:
    """The patch after the part graph's boundary smoothing (as ``_Regularizer.smooth_boundaries``: a face
    with two or more edges on the boundary, all to the same side, flips to that side; an independent set
    per round, in face order).  The patch is judged as it will be cut, so a ragged edge cannot close the
    tunnel again.  ``target``: the spine across the part's boundary that the patch joins (-1: none);
    ``fixed``: faces that never flip (D-21 seed faces)."""
    patch = patch.copy()
    outside = np.where(across == target, 1, 3) if target >= 0 else np.full(across.shape, 3)
    for _ in range(100):
        side = np.where(keep, patch.astype(np.int64), 2)  # 0 part, 1 patch, 2 moved earlier
        code = np.where(geo.nb >= 0, side[np.maximum(geo.nb, 0)], outside)
        diff = code != side[:, None]
        first = code[np.arange(len(code)), np.argmax(diff, axis=1)]
        same = np.where(diff, code == first[:, None], True).all(1)
        cand = keep & (diff.sum(1) >= 2) & same & (first <= 1)
        if fixed is not None:
            cand &= ~fixed
        cand = np.flatnonzero(cand)
        if len(cand) == 0:
            break
        taken = np.zeros(len(patch), dtype=bool)
        for i in cand.tolist():
            nbi = geo.nb[i]
            if taken[nbi[nbi >= 0]].any():
                continue
            taken[i] = True
            patch[i] = first[i] == 1
    return patch & keep


def _smallest(seeds, keep, genus, geo, graph, across, fixed, bound, target_of, vertices, pfaces, min_faces) -> np.ndarray | None:
    """The smallest patch grown from ``seeds`` (local face ids) whose removal takes exactly one tunnel out
    of the part and leaves it one piece, as it will be cut; None if there is none, or none of at most
    ``bound`` faces."""
    sub = np.flatnonzero(keep)
    dist = np.full(len(keep), np.inf)
    dist[sub] = dijkstra(graph[sub][:, sub], indices=np.searchsorted(sub, seeds), min_only=True)
    ts = np.unique(dist[np.isfinite(dist)])
    if bound is not None:
        ts = ts[:bound]  # a patch grown to ts[k] has more than k faces
    if len(ts) == 0:
        return None

    def rest(t, settled=False):
        grown = (dist <= t) & keep
        if not settled:
            return keep & ~grown
        # pieces of the part the patch cuts off go with it, if smaller than the patch; then the
        # boundary as it will be cut
        patch = keep & ~geo.main_piece(keep & ~grown)
        if patch.sum() > 2 * grown.sum():
            return keep  # it would cut off a big piece of the part
        target = target_of(patch)
        patch = _settle(patch, keep, geo, across, target, fixed)
        if 2 * patch.sum() > keep.sum() or patch.sum() < min_faces:
            return keep  # never more than half the part, nor too small to be a part
        if target < 0 and capped_volume(vertices, pfaces[patch]) <= 0:
            return keep  # a new spine must close into a positive volume
        return geo.main_piece(keep & ~patch)

    if geo.count(rest(ts[-1]))[0] >= genus:
        return None
    lo, hi = 0, len(ts) - 1  # smallest threshold whose patch removes a tunnel (genus never grows as it grows)
    while lo < hi:
        mid = (lo + hi) // 2
        if geo.count(rest(ts[mid]))[0] < genus:
            hi = mid
        else:
            lo = mid + 1
    k, k_fail = lo, lo - 1
    while k < len(ts):  # as it will be cut, the patch must still remove the tunnel
        g, _ = geo.count(rest(ts[k], True))
        if g < genus:
            break
        k_fail = k
        k = min(len(ts), max(k + 1, int(np.searchsorted(ts, ts[k] * 1.08))))
    if k >= len(ts):
        return None
    if g < genus - 1:  # one step took several tunnels: back off to take one at a time
        lo_, hi_ = k_fail, k
        while hi_ - lo_ > 1:
            mid = (lo_ + hi_) // 2
            gm = geo.count(rest(ts[mid], True))[0]
            if gm < genus:
                hi_, g = mid, gm
            else:
                lo_ = mid
        if g < genus - 1:
            return None
        k = hi_
    return ~rest(float(ts[k]), True) & keep


def capped_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Volume of a patch closed with a cap on each boundary loop: the smallest over the caps the output
    may use (earcut in either direction, and the fan), as ``_Regularizer.fix_dents`` measures a leaf.
    -inf if a loop is not simple."""
    try:
        loops = boundary_loops(faces)
    except NonSimpleLoopError:
        return -np.inf
    if not loops:
        return -np.inf
    c = vertices[np.concatenate([lp.vertices for lp in loops])].mean(axis=0)
    surf = _tet_volume(vertices[faces] - c)
    vols = []
    for reverse in (True, False):
        for fan in (False, True):
            v = surf
            for lp in loops:
                pts = vertices[lp.vertices]
                pts = pts[::-1] if reverse else pts
                tri = triangulate_loop(pts, force_fan=fan)
                cap = pts if tri.center is None else np.vstack([pts, tri.center[None, :]])
                tris = cap[tri.triangles]
                v += _tet_volume((tris if reverse else tris[:, ::-1]) - c)
            vols.append(v)
    return float(min(vols))


def vertex_neighbours(faces: np.ndarray, sel: np.ndarray) -> np.ndarray:
    """Faces sharing a vertex with the faces ``sel``."""
    verts = np.zeros(int(faces.max()) + 1, dtype=bool)
    verts[faces[sel].reshape(-1)] = True
    return np.flatnonzero(verts[faces].any(axis=1))
