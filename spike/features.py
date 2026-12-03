"""D-18 spike: cheap per-face features from sparse ops on the mesh and the existing SDF.

Everything is a sparse solve or a sparse mat-vec on the face graph or the
vertex cotan Laplacian; no skeleton, no extra rays.
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components, dijkstra


def face_graph(v, f, twin):
    """Face-dual graph: (a, b, shared edge length, centroid distance)."""
    h = np.arange(len(twin))
    keep = (twin >= 0) & (h < twin)
    a, b = h[keep] // 3, twin[keep] // 3
    src = f.reshape(-1)[h[keep]]
    tgt = f[:, [1, 2, 0]].reshape(-1)[h[keep]]
    elen = np.linalg.norm(v[src] - v[tgt], axis=1)
    c = v[f].mean(1)
    cdist = np.linalg.norm(c[a] - c[b], axis=1)
    return a, b, elen, np.maximum(cdist, 1e-9)


class FaceDiffusion:
    """Screened-Poisson smoothing on faces: (M + t L) u = M x, one factorization per scale."""

    def __init__(self, n, a, b, elen, cdist, area):
        w = elen / cdist  # finite-volume weights
        W = sp.coo_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()
        self.L = sp.diags(np.asarray(W.sum(1)).ravel()) - W
        self.M = sp.diags(area)
        self.area = area
        self._fac = {}

    def smooth(self, x, scale):
        if scale not in self._fac:
            A = (self.M + scale**2 * self.L).tocsc()
            self._fac[scale] = spla.factorized(A)
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            return self._fac[scale](self.area * x)
        return np.stack([self._fac[scale](self.area * x[:, j]) for j in range(x.shape[1])], axis=1)


def cotan_laplacian(v, f):
    """Vertex cotan Laplacian (positive semi-definite) and barycentric vertex areas."""
    n = len(v)
    L = sp.csr_matrix((n, n))
    rows, cols, vals = [], [], []
    tri = v[f]
    for k in range(3):
        i, j, o = f[:, (k + 1) % 3], f[:, (k + 2) % 3], f[:, k]
        e1 = v[i] - v[o]
        e2 = v[j] - v[o]
        cot = np.einsum("ij,ij->i", e1, e2) / np.maximum(np.linalg.norm(np.cross(e1, e2), axis=1), 1e-12)
        rows += [i, j]
        cols += [j, i]
        vals += [0.5 * cot, 0.5 * cot]
    W = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
    L = sp.diags(np.asarray(W.sum(1)).ravel()) - W
    fa = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    va = np.bincount(f.ravel(), weights=np.repeat(fa / 3.0, 3), minlength=n)
    return L, va


def vertex_normals(v, f):
    tri = v[f]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])  # area-weighted
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, f[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1), 1e-300)[:, None]


def curvatures(v, f, L, va):
    """Per-vertex mean curvature H (convex > 0 for outward normals) and Gaussian curvature K."""
    vn = vertex_normals(v, f)
    Hn = (L @ v) / (2.0 * va[:, None])
    H = np.einsum("ij,ij->i", Hn, vn)
    ang = np.zeros(len(v))
    for k in range(3):
        o, i, j = f[:, k], f[:, (k + 1) % 3], f[:, (k + 2) % 3]
        e1, e2 = v[i] - v[o], v[j] - v[o]
        c = np.einsum("ij,ij->i", e1, e2) / np.maximum(np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1), 1e-300)
        np.add.at(ang, o, np.arccos(np.clip(c, -1, 1)))
    K = (2 * np.pi - ang) / va
    return H, K, vn


def compute_features(mesh, scales=(150.0, 500.0, 1500.0), soma_seed_quantile=0.995, verbose=True):
    """Dict name -> per-face array, plus timings.  Scales in mesh units (nm here; mean edge ~45)."""
    t0 = time.perf_counter()
    T = {}
    v, f, twin, area = mesh.v, mesh.f, mesh.twin, mesh.area
    n = len(f)
    a, b, elen, cdist = face_graph(v, f, twin)
    D = FaceDiffusion(n, a, b, elen, cdist, area)
    F = {}
    sdf = np.maximum(mesh.sdf, 1e-4)
    ls = np.log(sdf)
    F["log_sdf"] = ls
    t = time.perf_counter()
    for s in scales:
        F[f"log_sdf_s{int(s)}"] = D.smooth(ls, s)
    T["sdf_diffusion"] = time.perf_counter() - t
    smax = int(scales[-1])
    # neck / constriction: local thickness relative to its large-scale neighbourhood
    F["sdf_ratio_local_large"] = ls - F[f"log_sdf_s{smax}"]
    F["sdf_ratio_mid_large"] = F[f"log_sdf_s{int(scales[1])}"] - F[f"log_sdf_s{smax}"]

    t = time.perf_counter()
    Lv, va = cotan_laplacian(v, f)
    H, K, vn = curvatures(v, f, Lv, va)
    Hf = H[f].mean(1)
    Kf = K[f].mean(1)
    # Local radius from SDF in mesh units (sidecar is normalized; scale is global, so only the
    # product's constant changes; use the raw max of the CGAL log as a rough scale).
    r_local = 0.5 * np.exp(F[f"log_sdf_s{int(scales[0])}"]) * 3320.0
    T["curvature"] = time.perf_counter() - t
    t = time.perf_counter()
    Hs = D.smooth(np.c_[Hf, Kf], scales[0])
    F["H_x_r"] = Hs[:, 0] * r_local  # dimensionless: ~0.5 cylinder, ~1 sphere, <0 saddle/neck
    disc = np.sqrt(np.maximum(Hs[:, 0] ** 2 - Hs[:, 1], 0))
    k1, k2 = Hs[:, 0] + disc, Hs[:, 0] - disc
    F["shape_index"] = (2 / np.pi) * np.arctan2(k1 + k2, k1 - k2 + 1e-30)
    F["H_x_r_s500"] = D.smooth(Hf, scales[1]) * r_local
    # normal variation: 1 - |smoothed normal| at the small scale
    fn = np.cross(v[f][:, 1] - v[f][:, 0], v[f][:, 2] - v[f][:, 0])
    fn /= np.maximum(np.linalg.norm(fn, axis=1), 1e-300)[:, None]
    ns = D.smooth(fn, scales[0])
    F["normal_var"] = 1.0 - np.linalg.norm(ns, axis=1)
    # protrusion: height of the face above the large-scale smoothed surface, in local radii of the large scale
    c = v[f].mean(1)
    cs = D.smooth(c, scales[-1])
    F["protrusion"] = np.einsum("ij,ij->i", c - cs, fn) / (0.5 * np.exp(F[f"log_sdf_s{smax}"]) * 3320.0)
    F["protrusion_s500"] = np.einsum("ij,ij->i", c - D.smooth(c, scales[1]), fn) / (
        0.5 * np.exp(F[f"log_sdf_s{int(scales[1])}"]) * 3320.0)
    T["curv_normals_protrusion"] = time.perf_counter() - t

    # graph distance to the soma: Dijkstra from the thickest large-scale faces (largest connected blob)
    t = time.perf_counter()
    big = F[f"log_sdf_s{smax}"]
    seeds = big >= np.quantile(big, soma_seed_quantile)
    G = sp.coo_matrix((np.r_[cdist, cdist], (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()
    sub = G[seeds][:, seeds]
    nc, comp = connected_components(sub, directed=False)
    keep = np.flatnonzero(seeds)[comp == np.argmax(np.bincount(comp, weights=area[seeds]))]
    dist = dijkstra(G, directed=False, indices=keep, min_only=True)
    soma_r = 0.5 * np.exp(big[keep]).mean() * 3320.0
    F["soma_dist"] = dist / soma_r
    T["soma_dijkstra"] = time.perf_counter() - t
    T["total"] = time.perf_counter() - t0
    if verbose:
        print("feature timings", {k: round(x, 2) for k, x in T.items()})
    return F, T, dict(G=G, D=D)
