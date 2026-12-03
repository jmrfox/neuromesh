"""Planar fitting and triangulation of closed 3D polygons (cut loops and holes)."""

from __future__ import annotations

from dataclasses import dataclass

import mapbox_earcut
import numpy as np


def newell_normal(points: np.ndarray) -> np.ndarray:
    """Area vector of a closed polygon (twice-area direction, not normalized).

    The polygon runs counter-clockwise when seen from the tip of this vector.
    """
    p = np.asarray(points, dtype=np.float64)
    q = np.roll(p, -1, axis=0)
    c = p.mean(axis=0)
    return 0.5 * np.cross(p - c, q - c).sum(axis=0)


@dataclass
class PlaneFit:
    centroid: np.ndarray
    normal: np.ndarray  # unit
    rms: float  # RMS distance of the points from the plane


def fit_plane(points: np.ndarray, orient_like: np.ndarray | None = None) -> PlaneFit:
    """Least-squares plane through ``points`` (centroid + smallest PCA axis).

    If ``orient_like`` is given the normal is flipped to agree with it.
    """
    p = np.asarray(points, dtype=np.float64)
    c = p.mean(axis=0)
    d = p - c
    _, _, vt = np.linalg.svd(d, full_matrices=False)
    n = vt[-1]
    if orient_like is not None and np.dot(n, orient_like) < 0:
        n = -n
    dist = d @ n
    return PlaneFit(centroid=c, normal=n / np.linalg.norm(n), rms=float(np.sqrt(np.mean(dist**2))))


def plane_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Right-handed orthonormal (u, w) with u x w = normal."""
    n = normal / np.linalg.norm(normal)
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(a, n)
    u /= np.linalg.norm(u)
    w = np.cross(n, u)
    return u, w


def _segments_intersect_count(p2: np.ndarray) -> int:
    """Number of pairs of non-adjacent polygon edges that properly cross."""
    n = len(p2)
    if n < 4:
        return 0
    a = p2
    b = np.roll(p2, -1, axis=0)
    total = 0
    chunk = max(1, 4_000_000 // n)
    idx = np.arange(n)
    for i0 in range(0, n, chunk):
        i = idx[i0 : i0 + chunk]
        a1, b1 = a[i][:, None, :], b[i][:, None, :]
        a2, b2 = a[None, :, :], b[None, :, :]

        def orient(p, q, r):
            return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (
                r[..., 0] - p[..., 0]
            )

        d1 = orient(a1, b1, a2)
        d2 = orient(a1, b1, b2)
        d3 = orient(a2, b2, a1)
        d4 = orient(a2, b2, b1)
        cross = (d1 * d2 < 0) & (d3 * d4 < 0)
        ii = i[:, None]
        jj = idx[None, :]
        adjacent = (jj == ii) | (jj == (ii + 1) % n) | (ii == (jj + 1) % n)
        cross &= ~adjacent & (jj > ii)
        total += int(cross.sum())
    return total


def polygon_is_simple_2d(p2: np.ndarray) -> bool:
    return _segments_intersect_count(p2) == 0


def _tri_area2d(p2: np.ndarray, tris: np.ndarray) -> np.ndarray:
    a, b, c = p2[tris[:, 0]], p2[tris[:, 1]], p2[tris[:, 2]]
    return 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))


@dataclass
class LoopTriangulation:
    triangles: np.ndarray  # (k, 3) indices into the loop (or loop + 1 for a centre vertex)
    center: np.ndarray | None  # extra vertex appended after the loop, if a fan was needed
    method: str  # "earcut" or "fan"


def triangulate_loop(
    points: np.ndarray, normal: np.ndarray | None = None, force_fan: bool = False
) -> LoopTriangulation:
    """Triangulate a closed 3D loop.

    Triangles follow the loop's own direction: a triangle that uses loop edge
    ``i -> i+1`` traverses it the same way.  The loop is projected onto the
    plane perpendicular to ``normal`` (default: its area vector) and cut with
    earcut.  If the projection is not a simple polygon, a fan around the loop's
    centroid is returned instead (one extra vertex).
    """
    p = np.asarray(points, dtype=np.float64)
    n = len(p)
    if n < 3:
        raise ValueError("loop needs at least 3 vertices")
    area_vec = newell_normal(p)
    if normal is None:
        normal = area_vec
    normal = np.asarray(normal, dtype=np.float64)
    if np.dot(normal, area_vec) < 0:
        normal = -normal
    if np.linalg.norm(normal) > 0 and not force_fan:
        u, w = plane_basis(normal)
        p2 = np.stack([(p - p.mean(0)) @ u, (p - p.mean(0)) @ w], axis=1)
        signed = 0.5 * np.sum(p2[:, 0] * np.roll(p2[:, 1], -1) - np.roll(p2[:, 0], -1) * p2[:, 1])
        if signed > 0 and polygon_is_simple_2d(p2):
            if n == 3:
                return LoopTriangulation(np.array([[0, 1, 2]]), None, "earcut")
            tris = mapbox_earcut.triangulate_float64(p2, np.array([n], dtype=np.uint32))
            tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
            if len(tris) == n - 2:
                areas = _tri_area2d(p2, tris)
                flip = areas < 0
                tris[flip] = tris[flip][:, ::-1]
                if np.isclose(np.abs(areas).sum(), signed, rtol=1e-6, atol=0):
                    return LoopTriangulation(tris, None, "earcut")
    centre = p.mean(axis=0)
    i = np.arange(n)
    tris = np.stack([i, (i + 1) % n, np.full(n, n)], axis=1)
    return LoopTriangulation(tris, centre, "fan")


def cap_geometry(vertices: np.ndarray, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """(area-weighted centroid, unit area normal, area) of an oriented triangle set."""
    a = vertices[triangles[:, 0]]
    b = vertices[triangles[:, 1]]
    c = vertices[triangles[:, 2]]
    cr = np.cross(b - a, c - a)
    areas = 0.5 * np.linalg.norm(cr, axis=1)
    total = float(areas.sum())
    centres = (a + b + c) / 3.0
    centroid = (centres * areas[:, None]).sum(0) / total if total > 0 else centres.mean(0)
    nvec = cr.sum(0)
    norm = np.linalg.norm(nvec)
    normal = nvec / norm if norm > 0 else np.array([0.0, 0.0, 1.0])
    return centroid, normal, total
