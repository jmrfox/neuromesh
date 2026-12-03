"""Control: baseline 1-D GMM with the thin-class log-posterior biased by b (moves the spine/dendrite boundary)."""
import json, sys, time
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *
from cluster import graph_cut
from tunnels import count_tunnels
from neuromesh.partition.segment import fit_mixture, log_normalize
mesh = Mesh(); hint, hseg = hint_labels(len(mesh.f))
p, means = fit_mixture(log_normalize(mesh.sdf), 3)
out = {}
for b in [float(x) for x in sys.argv[1:]]:
    lp = np.log(np.maximum(p, 1e-12)); lp[:, 0] += b
    q = np.exp(lp - lp.max(1, keepdims=True)); q /= q.sum(1, keepdims=True)
    t = time.perf_counter(); segs, labels, n = graph_cut(mesh, q); tg = time.perf_counter() - t
    thr = mesh.sdf[labels == 0].max()
    try:
        res = downstream(mesh, segs)
    except RuntimeError as e:
        print(b, "failed", e); continue
    ev = evaluate(mesh, hint, hseg, res)
    tun, per = count_tunnels(mesh, res["tree"].labels, res["face_kind"])
    name = f"bias_{b:g}"
    np.save(OUT / f"kind_{name}.npy", res["face_kind"].astype(str)); np.save(OUT / f"parts_{name}.npy", res["tree"].labels)
    out[name] = dict(ev, tunnels=tun, thin_max_sdf=float(thr), segments=n, t_cut=tg, t_merge=res["t_merge"])
    r = out[name]
    print(f"{name}: thin<= {thr:.3f} segs {n} agree {r['agree']:.3f} recall s/d/sp {r['recall_soma']:.2f}/{r['recall_dendrite']:.2f}/{r['recall_spine']:.2f} "
          f"spines {r['spines']} dend {r['dendrites']} recov {r['hint_spines_recovered']} D13 {sum(r['mixed'].values())} tunnels {tun} {per}", flush=True)
(OUT / "bias.json").write_text(json.dumps(out, indent=1))
