"""Graph-cut segmentation from SDF values (port of CGAL's segmentation_from_sdf_values).

1. Log-normalize the SDF values and fit a 1D Gaussian mixture (k clusters).
2. Data term: -log(posterior) per face and cluster.
3. Smoothness term per interior edge: -log(normalized dihedral angle) x lambda,
   with convex edges' angles scaled by 0.08 so cuts prefer concave creases.
4. Minimize with alpha-expansion graph cuts (PyMaxflow), starting from the
   most likely cluster per face.
5. Each connected piece of a cluster becomes one segment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import maxflow
import numpy as np
from sklearn.mixture import GaussianMixture

from .topology import halfedges, label_components, twin_halfedges

DEFAULT_CLUSTERS = 3
DEFAULT_LAMBDA = 0.22
_LOG_ALPHA = 5.0
_EPS = 1e-5
_CONVEX_FACTOR = 0.08


@dataclass
class SegmentResult:
    segments: np.ndarray  # segment id per face, 0..n_segments-1
    clusters: np.ndarray  # cluster (graph-cut label) per face
    n_segments: int
    energy: float
    gmm_means: np.ndarray


def log_normalize(sdf: np.ndarray, alpha: float = _LOG_ALPHA) -> np.ndarray:
    return np.log(np.clip(sdf, 0.0, None) * alpha + 1.0) / math.log(alpha + 1.0)


def edge_weights(vertices: np.ndarray, faces: np.ndarray, twin: np.ndarray, lam: float):
    """(face_a, face_b, weight) for every interior edge, as CGAL computes them."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]
    h = np.arange(len(twin))
    keep = (twin >= 0) & (h < twin)
    h1 = h[keep]
    h2 = twin[keep]
    fa, fb = h1 // 3, h2 // 3
    cosang = np.clip(np.einsum("ij,ij->i", n[fa], n[fb]), -1.0, 1.0)
    angle = np.arccos(cosang) / math.pi
    # Convex if b's far vertex lies below a's plane.
    src, _ = halfedges(f)
    opp_b = f[fb, (h2 % 3 + 2) % 3]
    convex = np.einsum("ij,ij->i", n[fa], v[opp_b] - v[src[h1]]) < 0
    angle = np.where(convex, angle * _CONVEX_FACTOR, angle)
    w = -np.log(np.maximum(angle, _EPS)) * lam
    return fa, fb, w


def fit_mixture(x: np.ndarray, k: int, seed: int = 0, n_init: int = 5):
    gmm = GaussianMixture(
        n_components=k, covariance_type="full", init_params="k-means++",
        n_init=n_init, max_iter=200, random_state=seed, reg_covar=1e-8,
    )
    gmm.fit(x.reshape(-1, 1))
    # Order clusters by mean thickness so labels are stable between runs.
    order = np.argsort(gmm.means_[:, 0])
    proba = gmm.predict_proba(x.reshape(-1, 1))[:, order]
    return proba, gmm.means_[order, 0]


def _energy(labels, data, fa, fb, w):
    return float(data[np.arange(len(labels)), labels].sum() + w[labels[fa] != labels[fb]].sum())


def alpha_expansion(data: np.ndarray, fa: np.ndarray, fb: np.ndarray, w: np.ndarray,
                    init: np.ndarray, max_cycles: int = 10) -> tuple[np.ndarray, float]:
    """Minimize sum data[p, l_p] + sum w_pq [l_p != l_q] by alpha-expansion."""
    n, k = data.shape
    labels = init.astype(np.int64).copy()
    best = _energy(labels, data, fa, fb, w)
    big = 1e9
    for _ in range(max_cycles):
        improved = False
        for alpha in range(k):
            lp, lq = labels[fa], labels[fb]
            A = w * (lp != lq)
            B = w * (lp != alpha)
            C = w * (lq != alpha)
            # E(xp, xq) = A + (C-A) xp + (0-C) xq + (B+C-A)(1-xp) xq ;  x = 1 means "take alpha"
            u0 = data[np.arange(n), labels].copy()  # cost if node keeps its label
            u1 = data[:, alpha].copy()  # cost if node switches to alpha
            u1 += np.bincount(fa, weights=C - A, minlength=n) - np.bincount(fb, weights=C, minlength=n)
            u0 = np.where(labels == alpha, big, u0)
            pair = B + C - A
            g = maxflow.Graph[float](n, len(fa))
            nodes = g.add_nodes(n)
            m = np.minimum(u0, u1)
            # A node in the sink segment (x=1) pays its source capacity.
            g.add_grid_tedges(nodes, u1 - m, u0 - m)
            nz = pair > 0
            g.add_edges(fa[nz], fb[nz], pair[nz], np.zeros(int(nz.sum())))
            g.maxflow()
            x = g.get_grid_segments(nodes).astype(bool)
            cand = np.where(x, alpha, labels)
            e = _energy(cand, data, fa, fb, w)
            if e < best - 1e-9 * max(1.0, abs(best)):
                labels, best, improved = cand, e, True
        if not improved:
            break
    return labels, best


def segment_from_sdf(
    vertices: np.ndarray,
    faces: np.ndarray,
    sdf: np.ndarray,
    clusters: int = DEFAULT_CLUSTERS,
    lam: float = DEFAULT_LAMBDA,
    seed: int = 0,
    twin: np.ndarray | None = None,
) -> SegmentResult:
    faces = np.asarray(faces, dtype=np.int64)
    if twin is None:
        twin = twin_halfedges(faces, len(vertices))
    x = log_normalize(np.asarray(sdf, dtype=np.float64))
    proba, means = fit_mixture(x, clusters, seed=seed)
    data = -np.log(np.maximum(proba, _EPS))
    fa, fb, w = edge_weights(vertices, faces, twin, lam)
    labels, energy = alpha_expansion(data, fa, fb, w, np.argmax(proba, axis=1))
    n_seg, comp = label_components(twin, labels)
    # Number segments in order of first appearance in face order, as CGAL does.
    _, first = np.unique(comp, return_index=True)
    remap = np.empty(n_seg, dtype=np.int64)
    remap[np.argsort(first)] = np.arange(n_seg)
    return SegmentResult(remap[comp], labels, int(n_seg), energy, means)
