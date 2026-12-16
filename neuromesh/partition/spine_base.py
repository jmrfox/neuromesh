"""D-29: give a spine its base back when a tunnel shows the base was left in the soma or a dendrite.

Tunnels (genus > 0) belong in spines only (D-9), but traced meshes also carry artifact holes.
When a soma/dendrite part P has a tunnel, each spine S attached to P is tried in turn:

1. From each of S's junction loops with P on its own (attachment or contact), grow a patch over
   P's surface (shortest path between face centres), to the smallest reach at which handing the
   patch to S removes a tunnel from P.  The patch is judged as it will be cut: pieces of P it cuts
   off go with it (if smaller than the grown patch) and its boundary is smoothed as the part graph
   smooths it.  The growth stops at ``max_reach`` junction radii (``sqrt(loop area / pi)``).
   One loop at a time: fronts grown from several loops at once can meet and close a loop of P
   that is not a spine base (on the test cell, TS15's four loops together took an artifact hole).
2. Move it only if the patch is as thin as a spine: its median SDF, on a log scale between S's
   median (0) and P's (1), scores under ``max_score``.  Further tunnels next to the same loop
   are judged on the faces added since the last move only, so a real spine base does not pull a
   neighbouring artifact hole along.

A patch that holds annotated points of another section (D-21), or that would touch a third part,
is not moved.  The caller rebuilds the part graph from the new labels, so the junctions are cut
and capped as usual.  Cost: one shortest-path search and a few genus counts per junction loop of a
part that has a tunnel; no skeleton.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, dijkstra

from .merge import SPINE, PartGraph, _loop_area

DEFAULT_MAX_REACH = 4.0  # junction radii
DEFAULT_MAX_SCORE = 0.5  # 0 = as thin as the spine, 1 = as thick as the parent (log scale)
MIN_THICKNESS_RATIO = 2.0  # the parent's median SDF must be at least this many times the spine's


@dataclass
class Move:
    """One patch handed from a soma/dendrite part to a spine (part ids of the graph it was found on)."""

    part: int
    spine: int
    faces: np.ndarray  # input face ids
    tunnels: int
    steps: list[tuple[float, float]]  # (thickness score, reach in junction radii) per tunnel


@dataclass
class Attempt:
    """Why a spine's patch did not take a tunnel (part ids of the graph it was found on)."""

    part: int
    spine: int
    reason: str  # "{spine}" stands for the spine part, filled in by the caller
    order: int  # sorts the reasons: a measured patch first, then the rest
    patch: np.ndarray | None = None  # local faces of the patch it measured (None: no tunnel in reach)


@dataclass
class SpineBaseResult:
    labels: np.ndarray  # part id per input face after the moves (old part ids)
    moves: list[Move] = field(default_factory=list)
    attempts: list[Attempt] = field(default_factory=list)
    tunnels: dict[int, int] = field(default_factory=dict)  # part -> genus before
    reasons: dict[int, list[Attempt]] = field(default_factory=dict)  # part -> why each left tunnel stayed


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
        both = keep[self.h1 // 3] & keep[self.h2 // 3]
        g = sp.coo_matrix((np.ones(int(both.sum())), (self.h1[both] // 3, self.h2[both] // 3)), shape=(self.nf,) * 2)
        _, comp = connected_components(g, directed=False)
        big = np.bincount(comp[keep]).argmax()
        return keep & (comp == big)

    def count(self, keep: np.ndarray) -> tuple[int, int]:
        """(genus, pieces) of the faces where ``keep`` is True."""
        keep = np.asarray(keep, dtype=bool)
        nk = int(keep.sum())
        if nk == 0:
            return 0, 0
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
        return int(round((2 * pieces - chi - loops) / 2)), int(pieces)


def _log_score(patch: float, spine: float, parent: float) -> float:
    """Where ``patch`` sits between ``spine`` (0) and ``parent`` (1) on a log scale."""
    if not (patch > 0 and spine > 0 and parent > spine):
        return math.inf  # no thinner spine to compare with: never move
    return math.log(patch / spine) / math.log(parent / spine)


def fix_spine_bases(vertices: np.ndarray, faces: np.ndarray, twin: np.ndarray, sdf: np.ndarray,
                    tree: PartGraph, *, seed_section: np.ndarray | None = None,
                    max_reach: float = DEFAULT_MAX_REACH, max_score: float = DEFAULT_MAX_SCORE) -> SpineBaseResult:
    """Find the patches to move (see the module docstring); ``tree`` is not changed."""
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    sdf = np.asarray(sdf, dtype=np.float64)
    labels = tree.labels.copy()
    kinds = tree.kinds
    out = SpineBaseResult(labels)
    centres = vertices[faces].mean(axis=1)
    n_parts = len(kinds)
    locked = None if seed_section is None else np.asarray(seed_section)
    loops_of: dict[tuple[int, int], list[np.ndarray]] = {}
    for s in tree.junctions:
        for p, q in ((s.parent, s.child), (s.child, s.parent)):
            if kinds[p] != SPINE and kinds[q] == SPINE:
                loops_of.setdefault((p, q), []).append(s.vertices)
    spine_faces = {q: np.flatnonzero(tree.labels == q) for _, q in loops_of}
    med_spine = {q: float(np.median(sdf[fs])) for q, fs in spine_faces.items()}
    spine_secs = {q: (set() if locked is None else set(np.unique(locked[fs]).tolist()) - {-1})
                  for q, fs in spine_faces.items()}
    for part in range(n_parts):
        if kinds[part] == SPINE:
            continue
        pf = np.flatnonzero(labels == part)
        geo = _Patch(faces[pf])
        keep = np.ones(len(pf), dtype=bool)
        genus, _ = geo.count(keep)
        if genus == 0:
            continue
        out.tunnels[part] = genus
        spines = sorted(q for p, q in loops_of if p == part)
        if not spines:
            out.reasons[part] = [Attempt(part, -1, "no spine attached to this part", 2)] * genus
            continue
        med_part = float(np.median(sdf[pf]))
        attempts: list[Attempt] = []
        # face graph of the part, weighted by the distance between face centres
        a, b = pf[geo.h1 // 3], pf[geo.h2 // 3]
        w = np.linalg.norm(centres[a] - centres[b], axis=1)
        la, lb = geo.h1 // 3, geo.h2 // 3
        graph = sp.csr_matrix((np.r_[w, w], (np.r_[la, lb], np.r_[lb, la])), shape=(len(pf),) * 2)
        across = labels[twin[(3 * pf[:, None] + np.arange(3)).reshape(-1)] // 3].reshape(-1, 3)
        for spine in spines:
            if med_part < MIN_THICKNESS_RATIO * med_spine[spine]:
                attempts.append(Attempt(part, spine, f"{{spine}} and the parent are too alike in thickness (the "
                                                     f"parent's median is {med_part / med_spine[spine]:.2f} times "
                                                     f"the spine's, under {MIN_THICKNESS_RATIO:g})", 1))
                continue
            for loop in loops_of[(part, spine)]:
                if genus == 0:
                    break
                move, attempt = _grow(part, spine, pf, keep, genus, geo, graph, faces, labels, sdf, med_part,
                                      med_spine[spine], spine_secs[spine], vertices, loop, locked, max_reach,
                                      max_score, across)
                if attempt is not None:
                    attempts.append(attempt)
                if move is None:
                    continue
                keep[np.searchsorted(pf, move.faces)] = False
                labels[move.faces] = spine
                genus -= move.tunnels
                out.moves.append(move)
        out.attempts += attempts
        if genus:
            out.reasons[part] = _reasons(attempts, keep, genus, geo, max_reach)
    out.labels = labels
    return out


def _reasons(attempts: list[Attempt], keep: np.ndarray, genus: int, geo: _Patch, max_reach: float) -> list[Attempt]:
    """One reason per tunnel left in a part.  An attempt that measured a patch speaks for the tunnel that
    patch would remove, if that tunnel is still there after the moves (its patch still lowers the count);
    the other tunnels had no patch within reach."""
    out = []
    for a in sorted(attempts, key=lambda a: a.order):
        if len(out) == genus:
            break
        if a.patch is not None and geo.count(keep & ~a.patch)[0] < genus:
            out.append(a)
        elif a.patch is None and a.order < 2:
            out.append(a)  # a reason that holds for every tunnel near that spine (thickness too alike)
    part = attempts[0].part if attempts else -1
    while len(out) < genus:
        out.append(Attempt(part, -1, f"no spine's patch within {max_reach:g} junction radii removes it", 2))
    return out


def _settle(patch: np.ndarray, keep: np.ndarray, geo: _Patch, across: np.ndarray, spine: int,
            fixed: np.ndarray | None) -> np.ndarray:
    """The patch after the part graph's boundary smoothing (as ``_Regularizer.smooth_boundaries``: a face
    with two or more edges on the boundary, all to the same side, flips to that side; an independent set
    per round, in face order).  The patch is judged as it will be cut, so a ragged edge cannot close the
    tunnel again.  ``fixed``: faces that never flip (D-21 seed faces)."""
    patch = patch.copy()
    for _ in range(100):
        side = np.where(keep, patch.astype(np.int64), 2)  # 0 part, 1 patch, 2 moved earlier
        code = np.where(geo.nb >= 0, side[np.maximum(geo.nb, 0)], np.where(across == spine, 1, 3))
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


def _grow(part, spine, pf, keep, genus, geo, graph, faces, labels, sdf, med_part, med_spine, spine_secs, vertices,
          loop, locked, max_reach, max_score, across) -> tuple[Move | None, Attempt | None]:
    """Grow a patch over ``part`` from one junction loop of ``spine``: what moves, and why it stopped."""
    radius = math.sqrt(_loop_area(vertices, loop) / math.pi)
    seeds = np.flatnonzero(np.isin(faces[pf], loop).any(axis=1) & keep)
    if radius <= 0 or len(seeds) == 0:
        return None, None  # a degenerate loop, or one already inside an earlier patch
    limit = max_reach * radius
    if keep.all():
        dist = dijkstra(graph, indices=seeds, min_only=True, limit=limit)
    else:
        sub = np.flatnonzero(keep)
        dist = np.full(len(pf), np.inf)
        dist[sub] = dijkstra(graph[sub][:, sub], indices=np.searchsorted(sub, seeds), min_only=True, limit=limit)
    ts = np.unique(dist[np.isfinite(dist)])
    moved = np.zeros(len(pf), dtype=bool)
    steps: list[tuple[float, float]] = []
    attempt = None

    fixed = None if locked is None else locked[pf] >= 0

    def rest(t, settled=False):
        grown = (dist <= t) & keep
        if not settled:
            return keep & ~grown
        # pieces of the part the patch cuts off go with it, if smaller than the patch; then the
        # boundary as it will be cut
        patch = keep & ~geo.main_piece(keep & ~grown)
        if patch.sum() > 2 * grown.sum():
            return keep  # it would cut off a big piece: not a spine base
        patch = _settle(patch, keep, geo, across, spine, fixed)
        return geo.main_piece(keep & ~patch)

    g_cur = genus
    while g_cur > 0 and len(ts):
        if geo.count(rest(ts[-1]))[0] >= g_cur:
            break  # no tunnel within reach of this loop
        lo, hi = 0, len(ts) - 1  # smallest threshold whose patch removes a tunnel (genus never grows as it grows)
        while lo < hi:
            mid = (lo + hi) // 2
            if geo.count(rest(ts[mid]))[0] < g_cur:
                hi = mid
            else:
                lo = mid + 1
        k, k_fail = lo, lo - 1
        while k < len(ts):  # as it will be cut, the patch must still remove the tunnel
            g, _ = geo.count(rest(ts[k], True))
            if g < g_cur:
                break
            k_fail = k
            k = min(len(ts), max(k + 1, int(np.searchsorted(ts, ts[k] * 1.08))))
        if k >= len(ts):
            break
        if g < g_cur - 1:  # one step took several tunnels: back off to take one at a time
            a, b = k_fail, k
            while b - a > 1:
                mid = (a + b) // 2
                gm = geo.count(rest(ts[mid], True))[0]
                if gm < g_cur:
                    b, g = mid, gm
                else:
                    a = mid
            k = b
        t = float(ts[k])
        patch = ~rest(t, True) & keep
        added = patch & ~moved
        reach = t / radius
        if g < g_cur - 1:
            attempt = Attempt(part, spine, f"the patch of {{spine}} takes {g_cur - g} tunnels at once (reach "
                                           f"{reach:.1f} junction radii), so neither is judged on its own", 1, patch)
            break
        score = _log_score(float(np.median(sdf[pf[added]])), med_spine, med_part)
        if score >= max_score:
            attempt = Attempt(part, spine, f"the patch of {{spine}} is too thick (thickness score {score:.2f}, "
                                           f"reach {reach:.1f} junction radii)", 0, patch)
            break
        if locked is not None:
            secs = set(np.unique(locked[pf[added]]).tolist()) - {-1}
            if secs - spine_secs:
                attempt = Attempt(part, spine, "the patch of {spine} holds points of another section", 1, patch)
                break
        steps.append((score, reach))
        moved = patch
        g_cur = g
    if not steps:
        return None, attempt
    touched = np.unique(labels[_vertex_neighbours(faces, pf[moved])])
    others = np.setdiff1d(touched, [part, spine])
    if others.size:
        return None, Attempt(part, spine, "the patch of {spine} would touch another part", 1, moved)
    return Move(part, spine, pf[moved], genus - g_cur, steps), attempt


def _vertex_neighbours(faces: np.ndarray, sel: np.ndarray) -> np.ndarray:
    """Faces sharing a vertex with the faces ``sel``."""
    verts = np.zeros(int(faces.max()) + 1, dtype=bool)
    verts[faces[sel].reshape(-1)] = True
    return np.flatnonzero(verts[faces].any(axis=1))
