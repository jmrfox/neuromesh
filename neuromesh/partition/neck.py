"""D-30: a spine starts at its neck.

A spine part can hold a wide, flat base lying on its parent (a plate on the soma, D-15 having
joined it to the neck and head as the spine's "foot").  Walking out over the spine's surface
from its attachment loop, the length of the ring at each walking distance (the cross-section)
shows it: long at the plate's rim, then short at the neck, then long again at the head.

``find_neck`` measures that profile.  The neck is the shortest ring between the base and the
spine's far end (or its labelled points) beyond which the spine widens to at least ``WIDEN``
times the neck: a tapering tip is not a neck.  When the neck ring is at most ``ratio`` of the
base ring, the boundary moves out to the base end of the neck (the first ring, walking out,
within ``NECK_BAND`` of the neck's length) and the plate, with any bump on it, goes to the
parent.  Cost: one shortest-path search per spine and a ring length per level; no skeleton.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

DEFAULT_SPINE_NECK_RATIO = 0.25  # neck ring <= this fraction of the base ring: move the base to the parent
WIDEN = 2.0  # beyond a real neck the spine reaches at least this many times the neck's ring length
NECK_BAND = 1.5  # cut at the first ring (walking out) no longer than this many times the neck ring
LEVELS = 80  # rings measured per spine


@dataclass
class Neck:
    depth: np.ndarray  # walking distance from the base, per vertex (inf: not on the spine)
    cut: float  # walking distance of the cut
    ratio: float  # neck ring / base ring
    base_ring: float
    neck_ring: float


def walking_distance(vertices: np.ndarray, faces: np.ndarray, sources: np.ndarray) -> np.ndarray:
    """Shortest distance along the edges of ``faces`` from any of ``sources``, per vertex."""
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    w = np.linalg.norm(vertices[e[:, 0]] - vertices[e[:, 1]], axis=1)
    n = len(vertices)
    g = sp.coo_matrix((w, (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    return dijkstra(g.maximum(g.T), indices=np.asarray(sources), min_only=True)


def ring_lengths(vertices: np.ndarray, faces: np.ndarray, d: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Length of the curve d = t over ``faces`` (d per vertex, linear on each face), per level t."""
    dv = d[faces]
    ok = np.isfinite(dv).all(1)
    dv, f = dv[ok], faces[ok]
    o = np.argsort(dv, axis=1)
    ds = np.take_along_axis(dv, o, 1)
    p = vertices[np.take_along_axis(f, o, 1)]  # (m, 3 corners, 3)
    a, b, c = p[:, 0], p[:, 1], p[:, 2]
    da, db, dc = ds[:, 0], ds[:, 1], ds[:, 2]
    out = np.zeros(len(levels))

    def frac(t, lo, hi):  # where t lies between lo and hi (the crossed edges have hi > lo)
        return np.clip((t - lo) / np.maximum(hi - lo, 1e-300), 0.0, 1.0)[:, None]

    for k, t in enumerate(levels):
        m = (da < t) & (t <= dc)
        if not m.any():
            continue
        p1 = a[m] + frac(t, da[m], dc[m]) * (c[m] - a[m])
        low = (t <= db[m])[:, None]
        p2 = np.where(low, a[m] + frac(t, da[m], db[m]) * (b[m] - a[m]),
                      b[m] + frac(t, db[m], dc[m]) * (c[m] - b[m]))
        out[k] = np.linalg.norm(p1 - p2, axis=1).sum()
    return out


def find_neck(vertices: np.ndarray, faces: np.ndarray, base: np.ndarray, ratio: float,
              target_vertices: np.ndarray | None = None) -> Neck | None:
    """The neck of the spine made of ``faces`` (input faces, vertex ids into ``vertices``) attached
    through the loop ``base`` (vertex ids), if it is at most ``ratio`` of the base ring.  The neck is
    searched between the base and the nearest of ``target_vertices`` (the spine's labelled points), or
    the far end."""
    d = walking_distance(vertices, faces, base)
    vd = d[np.unique(faces)]
    far = float(vd[np.isfinite(vd)].max(initial=0.0))
    if far <= 0:
        return None
    levels = np.linspace(0.0, far, LEVELS + 1)[1:-1]
    rings = ring_lengths(vertices, faces, d, levels)
    if rings[0] <= 0:
        return None
    reach = far
    if target_vertices is not None and len(target_vertices):
        reach = float(d[target_vertices].min())
    # widest ring beyond each level
    beyond = np.maximum.accumulate(rings[::-1])[::-1]
    beyond = np.append(beyond[1:], 0.0)
    ok = (levels < reach) & (beyond >= WIDEN * rings) & (rings > 0)
    if not ok.any():
        return None
    k = int(np.argmin(np.where(ok, rings, np.inf)))
    r = float(rings[k] / rings[0])
    if r > ratio:
        return None
    j = int(np.flatnonzero(rings[: k + 1] <= NECK_BAND * rings[k])[0])
    return Neck(d, float(levels[j]), r, float(rings[0]), float(rings[k]))


def base_height(vertices: np.ndarray, loop: np.ndarray, faces: np.ndarray, radius: float) -> float:
    """How high a base stands off its parent (D-33): the median distance of its face centres
    from the plane fitted to its attachment ``loop`` (vertex ids), in units of ``radius``
    (the base ring's radius).  A flat plate scores about 0 however wide it is."""
    p = vertices[loop]
    c = p.mean(0)
    n = np.linalg.svd(p - c, full_matrices=False)[2][2]
    h = np.abs((vertices[faces].mean(1) - c) @ n)
    return float(np.median(h)) / radius
