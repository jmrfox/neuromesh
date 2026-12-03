"""Run baseline + clustering variants; write results.json and per-variant face kinds."""
import json, sys, time
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *
from features import compute_features
from cluster import FEATURE_SETS, run
from neuromesh.partition.segment import segment_from_sdf
from scipy.sparse.csgraph import dijkstra

only = sys.argv[1:]
mesh = Mesh()
hint, hseg = hint_labels(len(mesh.f))
F, TF, aux = compute_features(mesh)
G, D = aux["G"], aux["D"]
geo_spine = dijkstra(G, directed=False, indices=np.flatnonzero(hint == "spine"), min_only=True)
# label-free base-remnant metric: soma/dendrite faces standing > 0.35 local radii above the surface
# smoothed at 1000 (a scale no feature uses), within 600 of a predicted spine part.
c = mesh.v[mesh.f].mean(1)
fn = np.cross(mesh.v[mesh.f][:, 1] - mesh.v[mesh.f][:, 0], mesh.v[mesh.f][:, 2] - mesh.v[mesh.f][:, 0])
fn /= np.linalg.norm(fn, axis=1)[:, None]
height = np.einsum("ij,ij->i", c - D.smooth(c, 1000.0), fn) / (0.5 * np.exp(D.smooth(np.log(np.maximum(mesh.sdf,1e-4)), 1000.0)) * 3320)
np.save(OUT / "height1000.npy", height)

def bumps(fk):
    sp_faces = np.flatnonzero(fk == "spine")
    d = dijkstra(G, directed=False, indices=sp_faces, min_only=True) if len(sp_faces) else np.full(len(fk), np.inf)
    rem = (fk != "spine") & (F["sdf_ratio_local_large"] < -0.5) & (d < 300)
    return float(mesh.area[rem].sum() / 1e6)

results = {}
def record(name, segs, Tseg, info=None):
    res = downstream(mesh, segs)
    ev = evaluate(mesh, hint, hseg, res, geo_spine)
    ev["neck_remnant_um2"] = bumps(res["face_kind"])
    ev["time"] = {k: round(v, 2) for k, v in Tseg.items()}
    ev["time"]["merge_label"] = round(res["t_merge"], 2)
    if info: ev["info"] = info
    results[name] = ev
    np.save(OUT / f"kind_{name}.npy", res["face_kind"].astype(str))
    np.save(OUT / f"parts_{name}.npy", res["tree"].labels)
    print(name, json.dumps(ev), flush=True)

if not only or "baseline" in only:
    t = time.perf_counter(); seg = segment_from_sdf(mesh.v, mesh.f, mesh.sdf, twin=mesh.twin)
    record("baseline", seg.segments, {"segment": time.perf_counter() - t})

CONFIGS = {
    "sdf1_k3": ("sdf1", dict(k=3, temperature=1.0)),
    "ms_k3": ("sdf_ms", dict(k=3)),
    "shape_k3": ("sdf_ms_shape", dict(k=3)),
    "prot_k3": ("sdf_ms_shape_prot", dict(k=3)),
    "sdfprot_k3": ("sdf_prot", dict(k=3)),
    "ms_k6_3": ("sdf_ms", dict(k=6, three=True)),
    "shape_k6_3": ("sdf_ms_shape", dict(k=6, three=True)),
    "prot_k6_3": ("sdf_ms_shape_prot", dict(k=6, three=True)),
    "sdfprot_k6_3": ("sdf_prot", dict(k=6, three=True)),
    "all_k6_3": ("all", dict(k=6, three=True)),
    "prot_k10_3": ("sdf_ms_shape_prot", dict(k=10, three=True)),
    "prot_dp_3": ("sdf_ms_shape_prot", dict(bayes=True, three=True)),
    "ms_k6": ("sdf_ms", dict(k=6)),
    "base_k3": ("base", dict(k=3)),
    "base_k6_3": ("base", dict(k=6, three=True)),
    "base_nonv_k3": ("base_nonv", dict(k=3)),
    "base_nonv_k6_3": ("base_nonv", dict(k=6, three=True)),
}
for name, (fs, kw) in CONFIGS.items():
    if only and name not in only:
        continue
    for lam in (0.22, 0.5, 1.0):
        segs, labels, p, info, T = run(mesh, F, FEATURE_SETS[fs], lam=lam, **kw)
        T["features"] = TF["total"]
        info["lambda"] = lam
        try:
            record(name, segs, T, info)
            break
        except RuntimeError as exc:
            print(name, "lambda", lam, "failed:", exc, flush=True)
            info.setdefault("failed_lambdas", []).append(lam)
    np.save(OUT / f"clusters_{name}.npy", labels)

prev = json.loads((OUT / "results.json").read_text()) if (OUT / "results.json").exists() and only else {}
prev.update(results)
(OUT / "results.json").write_text(json.dumps(prev, indent=1))
