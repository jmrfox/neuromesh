"""D-18 spike: Gaussianize features, mixture clustering, graph cut (existing alpha-expansion)."""

from __future__ import annotations

import time

import numpy as np
from sklearn.mixture import BayesianGaussianMixture, GaussianMixture
from sklearn.preprocessing import QuantileTransformer

from neuromesh.partition.segment import _EPS, alpha_expansion, edge_weights
from neuromesh.partition.topology import label_components

FEATURE_SETS = {
    "sdf1": ["log_sdf"],
    "sdf_ms": ["log_sdf", "log_sdf_s500", "log_sdf_s1500", "sdf_ratio_local_large"],
    "sdf_ms_shape": ["log_sdf", "log_sdf_s500", "log_sdf_s1500", "sdf_ratio_local_large",
                     "H_x_r", "shape_index", "normal_var"],
    "sdf_ms_shape_prot": ["log_sdf", "log_sdf_s500", "log_sdf_s1500", "sdf_ratio_local_large",
                          "H_x_r", "shape_index", "normal_var", "protrusion", "protrusion_s500"],
    "all": ["log_sdf", "log_sdf_s500", "log_sdf_s1500", "sdf_ratio_local_large",
            "H_x_r", "shape_index", "normal_var", "protrusion", "protrusion_s500", "soma_dist"],
    "base": ["log_sdf", "log_sdf_s500", "log_sdf_s1500", "sdf_ratio_local_large",
             "H_x_r_s500", "shape_index", "normal_var"],
    "base_nonv": ["log_sdf", "log_sdf_s500", "log_sdf_s1500", "sdf_ratio_local_large", "H_x_r_s500"],
    "sdf_prot": ["log_sdf", "log_sdf_s500", "log_sdf_s1500", "sdf_ratio_local_large",
                 "protrusion", "protrusion_s500"],
}


def gaussianize(F, names, n_sub=60000, seed=0):
    X = np.stack([F[k] for k in names], axis=1)
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(X), min(n_sub, len(X)), replace=False)
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=n_sub, random_state=seed)
    qt.fit(X[sub])
    return qt.transform(X), sub


def fit_gmm(Z, sub, k=None, ks=range(2, 11), bayes=False, seed=0):
    """GMM with k by BIC on the subsample, or a DP-pruned BayesianGaussianMixture."""
    Zs = Z[sub]
    info = {}
    if bayes:
        g = BayesianGaussianMixture(n_components=max(ks), weight_concentration_prior_type="dirichlet_process",
                                    weight_concentration_prior=1e-2, covariance_type="full", max_iter=500,
                                    random_state=seed, init_params="k-means++")
        g.fit(Zs)
        info["active"] = int((g.weights_ > 0.01).sum())
    elif k is None:
        bics = {}
        best = None
        for kk in ks:
            g = GaussianMixture(kk, covariance_type="full", n_init=2, random_state=seed, init_params="k-means++")
            g.fit(Zs)
            bics[kk] = g.bic(Zs)
            if best is None or bics[kk] < bics[best[0]]:
                best = (kk, g)
        g = best[1]
        info["bic"] = {kk: round(b / len(Zs), 4) for kk, b in bics.items()}
    else:
        g = GaussianMixture(k, covariance_type="full", n_init=3, random_state=seed, init_params="k-means++")
        g.fit(Zs)
    info["k"] = int(g.n_components)
    return g, info


def log_resp(g, Z, temperature=1.0):
    """Per-face log posteriors over components, likelihoods tempered by 1/temperature."""
    lp = g._estimate_weighted_log_prob(Z) / temperature
    lp -= lp.max(1, keepdims=True)
    p = np.exp(lp)
    p /= p.sum(1, keepdims=True)
    return p


def map_to_three(proba, sdf, area, seed=0):
    """Cluster -> thin/mid/thick class of the baseline's own 1-D GMM on log-normalized SDF (label-free).

    Each multivariate cluster takes the 1-D class with the largest area-weighted overlap.
    """
    from neuromesh.partition.segment import fit_mixture, log_normalize

    p1, means = fit_mixture(log_normalize(sdf), 3, seed=seed)
    w = proba * area[:, None]
    overlap = w.T @ p1  # (k, 3)
    return np.argmax(overlap, axis=1), means


def graph_cut(mesh, proba, lam=0.22):
    data = -np.log(np.maximum(proba, _EPS))
    fa, fb, w = edge_weights(mesh.v, mesh.f, mesh.twin, lam)
    labels, energy = alpha_expansion(data, fa, fb, w, np.argmax(proba, axis=1))
    n_seg, comp = label_components(mesh.twin, labels)
    _, first = np.unique(comp, return_index=True)
    remap = np.empty(n_seg, dtype=np.int64)
    remap[np.argsort(first)] = np.arange(n_seg)
    return remap[comp], labels, int(n_seg)


def run(mesh, F, names, mode="k", k=None, bayes=False, temperature=None, three=False, lam=0.22, seed=0):
    """Returns segments and timings.  ``three``: collapse clusters to 3 classes before the cut."""
    T = {}
    t = time.perf_counter()
    Z, sub = gaussianize(F, names, seed=seed)
    T["gaussianize"] = time.perf_counter() - t
    t = time.perf_counter()
    g, info = fit_gmm(Z, sub, k=k, bayes=bayes, seed=seed)
    temp = float(len(names)) if temperature is None else temperature
    p = log_resp(g, Z, temp)
    if bayes:
        keep = g.weights_ > 0.01
        p = p[:, keep]
        p /= p.sum(1, keepdims=True)
    T["mixture"] = time.perf_counter() - t
    if three:
        cls, means = map_to_three(p, mesh.sdf, mesh.area)
        p3 = np.zeros((len(p), 3))
        for c in range(3):
            p3[:, c] = p[:, cls == c].sum(1)
        info["cluster_class"] = cls.tolist()
        p = p3
    t = time.perf_counter()
    segs, labels, n_seg = graph_cut(mesh, p, lam=lam)
    T["graph_cut"] = time.perf_counter() - t
    info["segments"] = n_seg
    return segs, labels, p, info, T
