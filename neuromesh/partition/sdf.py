"""Shape diameter function (SDF): local thickness per face.

A port of CGAL's ``sdf_values``: for each face, rays are cast inward in a cone
around the reversed normal, outlier distances are dropped around the weighted
median, and the weighted mean of the rest is the face's raw SDF.  With
post-processing (the default, as in CGAL) faces with no hit are filled from
their neighbours, values are bilateral-smoothed over a window of face rings,
and the result is normalized linearly to [0, 1].
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import trimesh

from .topology import face_adjacency_matrix, twin_halfedges

DEFAULT_RAYS = 25
DEFAULT_CONE_ANGLE = 2.0 / 3.0 * math.pi
_GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))


@dataclass
class SdfResult:
    values: np.ndarray  # per face; normalized to [0, 1] when postprocessed
    raw_min: float
    raw_max: float
    missing: int  # faces with no valid ray hit before filling
    engine: str
    window: int  # bilateral smoothing window (face rings); 0 if not smoothed


def disk_samples(n: int) -> np.ndarray:
    """(n, 3) array of (x, y, weight) Vogel-spiral samples on the unit disk.

    Weights fall off with radius (a Gaussian, as CGAL's samplers do), so rays
    near the cone axis count more.
    """
    i = np.arange(n, dtype=np.float64)
    r = np.sqrt((i + 0.5) / n)
    q = i * _GOLDEN_ANGLE
    w = np.exp(-0.5 * (r / 0.75) ** 2)
    return np.stack([r * np.cos(q), r * np.sin(q), w], axis=1)


class RayCaster:
    """First-hit ray casting with embree (embreex), falling back to Open3D."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray, engine: str = "auto"):
        self.engine = None
        errors = []
        if engine in ("auto", "embree"):
            try:
                from embreex import rtcore_scene
                from embreex.mesh_construction import TriangleMesh

                self._scene = rtcore_scene.EmbreeScene()
                TriangleMesh(self._scene, np.asarray(vertices)[faces].astype(np.float32))
                self.engine = "embree"
            except Exception as exc:  # pragma: no cover - platform dependent
                errors.append(f"embree: {exc}")
        if self.engine is None and engine in ("auto", "open3d"):
            try:
                import open3d as o3d

                self._scene = o3d.t.geometry.RaycastingScene()
                self._scene.add_triangles(
                    o3d.core.Tensor(np.asarray(vertices, dtype=np.float32)),
                    o3d.core.Tensor(np.asarray(faces, dtype=np.uint32)),
                )
                self._o3d = o3d
                self.engine = "open3d"
            except Exception as exc:  # pragma: no cover - platform dependent
                errors.append(f"open3d: {exc}")
        if self.engine is None:
            raise RuntimeError(
                "no ray-casting backend available (install embreex, or neuromesh[open3d]): "
                + "; ".join(errors)
            )

    def first_hit(self, origins: np.ndarray, dirs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(distance, face index) of the first hit per ray; (inf, -1) on a miss."""
        if self.engine == "embree":
            res = self._scene.run(
                origins.astype(np.float32), dirs.astype(np.float32), output=1
            )
            fid = np.asarray(res["primID"], dtype=np.int64)
            t = np.asarray(res["tfar"], dtype=np.float64)
            miss = fid < 0
        else:
            rays = np.hstack([origins, dirs]).astype(np.float32)
            ans = self._scene.cast_rays(self._o3d.core.Tensor(rays))
            t = ans["t_hit"].numpy().astype(np.float64)
            fid = ans["primitive_ids"].numpy().astype(np.int64)
            miss = ~np.isfinite(t)
            fid[miss] = -1
        t = np.where(miss, np.inf, t)
        fid = np.where(miss, -1, fid)
        return t, fid


def _robust_mean(dist: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """CGAL's outlier removal: weighted median, drop |d - median| > 1.5 sigma, weighted mean.

    ``dist`` is (faces, rays) with NaN for invalid rays.
    """
    valid = np.isfinite(dist)
    w = np.where(valid, weights[None, :], 0.0)
    order = np.argsort(np.where(valid, dist, np.inf), axis=1)
    d_sorted = np.take_along_axis(dist, order, axis=1)
    w_sorted = np.take_along_axis(w, order, axis=1)
    cw = np.cumsum(w_sorted, axis=1)
    total = cw[:, -1]
    has = total > 0
    half = 0.5 * total
    mid = np.argmax(cw >= half[:, None], axis=1)
    median = np.take_along_axis(d_sorted, mid[:, None], axis=1)[:, 0]
    dev = np.where(valid, (dist - median[:, None]) ** 2, 0.0)
    sigma = np.sqrt(np.divide((dev * w).sum(1), total, out=np.zeros_like(total), where=has))
    keep = valid & (np.abs(dist - median[:, None]) <= 1.5 * sigma[:, None] + 1e-12)
    wk = np.where(keep, weights[None, :], 0.0)
    num = np.where(keep, dist, 0.0) * wk
    den = wk.sum(1)
    out = np.divide(num.sum(1), den, out=np.full(len(dist), np.nan), where=den > 0)
    return out


def raw_sdf(
    vertices: np.ndarray,
    faces: np.ndarray,
    rays: int = DEFAULT_RAYS,
    cone_angle: float = DEFAULT_CONE_ANGLE,
    engine: str = "auto",
    batch_rays: int = 2_000_000,
    caster: RayCaster | None = None,
) -> tuple[np.ndarray, str]:
    """Unsmoothed SDF per face (NaN where no ray found the opposite wall)."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    tri = v[f]
    centers = tri.mean(axis=1)
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nlen = np.linalg.norm(nrm, axis=1)
    degenerate = nlen <= 0
    nrm = nrm / np.where(degenerate, 1.0, nlen)[:, None]
    nrm[degenerate] = [0.0, 0.0, 1.0]  # placeholder; these faces get no value (filled later)
    inward = -nrm
    # Per-face tangent basis.
    a = np.where(np.abs(inward[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    u = np.cross(a, inward)
    u /= np.linalg.norm(u, axis=1)[:, None]
    w = np.cross(inward, u)
    samples = disk_samples(rays)
    radius = math.tan(cone_angle / 2.0)
    caster = caster or RayCaster(v, f, engine)
    edge = np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1).mean()
    eps = 1e-4 * edge

    n_faces = len(f)
    out = np.full(n_faces, np.nan)
    per_batch = max(1, batch_rays // rays)
    for s0 in range(0, n_faces, per_batch):
        sl = slice(s0, min(n_faces, s0 + per_batch))
        k = sl.stop - sl.start
        dirs = (
            inward[sl, None, :]
            + radius * samples[None, :, 0:1] * u[sl, None, :]
            + radius * samples[None, :, 1:2] * w[sl, None, :]
        )
        dirs /= np.linalg.norm(dirs, axis=2)[:, :, None]
        orig = np.broadcast_to(centers[sl, None, :], dirs.shape) + eps * dirs
        t, fid = caster.first_hit(orig.reshape(-1, 3), dirs.reshape(-1, 3))
        t = t.reshape(k, rays) + eps
        fid = fid.reshape(k, rays)
        # Accept a hit only if it reaches the inside of the far wall (acute angle
        # between the ray and that face's outward normal), and not the face itself.
        hit_n = nrm[np.maximum(fid, 0)]
        acute = np.einsum("krj,krj->kr", dirs, hit_n) > 0
        ok = (fid >= 0) & acute & (fid != np.arange(sl.start, sl.stop)[:, None]) & np.isfinite(t)
        ok &= ~degenerate[sl, None] & ~degenerate[np.maximum(fid, 0)]
        out[sl] = _robust_mean(np.where(ok, t, np.nan), samples[:, 2])
    return out, caster.engine


def fill_missing(values: np.ndarray, adj: sp.csr_matrix, max_iter: int = 1000) -> np.ndarray:
    """Give faces without a value the mean of their neighbours that have one."""
    v = values.copy()
    missing = ~np.isfinite(v)
    if not missing.any():
        return v
    if missing.all():
        raise ValueError("no face received a valid SDF ray hit")
    adjf = adj.astype(np.float64)
    for _ in range(max_iter):
        known = np.isfinite(v)
        if known.all():
            break
        s = adjf @ np.where(known, v, 0.0)
        c = adjf @ known.astype(np.float64)
        fill = ~known & (c > 0)
        if not fill.any():
            break
        v[fill] = s[fill] / c[fill]
    v[~np.isfinite(v)] = np.nanmedian(v)
    return v


def default_window(n_faces: int) -> int:
    """CGAL's bilateral window size: sqrt(faces / 2000) + 1 face rings."""
    return int(math.sqrt(n_faces / 2000.0)) + 1


def bilateral_smooth(
    values: np.ndarray, adj: sp.csr_matrix, window: int, chunk: int = 4096, max_pairs: int = 8_000_000
) -> np.ndarray:
    """CGAL-style bilateral filter over face rings up to ``window`` (one pass).

    Spatial weight: Gaussian in ring level with sigma = window / 2.  Range
    weight: Gaussian in value difference with sigma = 1.5 x the RMS deviation
    of the neighbourhood from the centre value.
    """
    n = len(values)
    if window <= 0 or n == 0:
        return values.copy()
    a = (adj + sp.identity(n, format="csr", dtype=np.int8)).astype(bool).tocsr()
    out = np.empty(n)
    sig_s = window / 2.0
    start = 0
    rows = chunk
    while start < n:
        stop = min(n, start + rows)
        idx = np.arange(start, stop)
        m = len(idx)
        seed = sp.csr_matrix((np.ones(m, dtype=bool), (np.arange(m), idx)), shape=(m, n))
        reached = seed
        level_parts = [seed.astype(np.int16)]
        for lev in range(1, window + 1):
            nxt = (reached @ a).astype(bool)
            new = (nxt.astype(np.int8) - reached.astype(np.int8)).tocsr()
            new.eliminate_zeros()
            new.data[:] = lev + 1  # store level + 1 so level 0 is not dropped as zero
            level_parts.append(new.astype(np.int16))
            reached = nxt
        lv = level_parts[0].astype(np.int16)
        lv.data[:] = 1
        for part in level_parts[1:]:
            lv = lv + part
        lv = lv.tocoo()
        if lv.nnz > max_pairs and rows > 64:
            rows = max(64, rows // 2)
            continue
        r, c, levp1 = lv.row, lv.col, lv.data.astype(np.float64) - 1.0
        centre = values[idx][r]
        diff = values[c] - centre
        cnt = np.bincount(r, minlength=m).astype(np.float64)
        dev = np.sqrt(np.bincount(r, weights=diff**2, minlength=m) / cnt)
        sig_r = 1.5 * dev
        safe = np.where(sig_r > 0, sig_r, 1.0)
        wgt = np.exp(-0.5 * (levp1 / sig_s) ** 2) * np.exp(-0.5 * (diff / safe[r]) ** 2)
        num = np.bincount(r, weights=wgt * values[c], minlength=m)
        den = np.bincount(r, weights=wgt, minlength=m)
        res = num / den
        res[dev == 0] = values[idx][dev == 0]
        out[idx] = res
        start = stop
    return out


def compute_sdf(
    mesh: trimesh.Trimesh,
    rays: int = DEFAULT_RAYS,
    cone_angle: float = DEFAULT_CONE_ANGLE,
    postprocess: bool = True,
    smoothing_window: int | None = None,
    engine: str = "auto",
) -> SdfResult:
    """SDF per face of a closed mesh, as CGAL's ``sdf_values``.

    ``smoothing_window`` overrides CGAL's window (sqrt(faces/2000)+1 rings);
    it only matters with ``postprocess``.
    """
    faces = np.asarray(mesh.faces, dtype=np.int64)
    raw, used = raw_sdf(mesh.vertices, faces, rays=rays, cone_angle=cone_angle, engine=engine)
    missing = int((~np.isfinite(raw)).sum())
    twin = twin_halfedges(faces, len(mesh.vertices))
    adj = face_adjacency_matrix(twin)
    vals = fill_missing(raw, adj)
    raw_min, raw_max = float(vals.min()), float(vals.max())
    window = 0
    if postprocess:
        window = default_window(len(faces)) if smoothing_window is None else int(smoothing_window)
        vals = bilateral_smooth(vals, adj, window)
        lo, hi = vals.min(), vals.max()
        vals = (vals - lo) / (hi - lo) if hi > lo else np.zeros_like(vals)
    return SdfResult(vals, raw_min, raw_max, missing, used, window)
