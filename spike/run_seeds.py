import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *
from cluster import FEATURE_SETS, run
from tunnels import count_tunnels
mesh = Mesh(); hint, hseg = hint_labels(len(mesh.f)); F = dict(np.load(OUT / "features.npz"))
for fs, k in [("sdf_prot", 3), ("sdf1", 3)]:
    for seed in (1, 2, 3):
        segs, *_ = run(mesh, F, FEATURE_SETS[fs], k=k, seed=seed, temperature=1.0 if fs == "sdf1" else None)
        try:
            res = downstream(mesh, segs)
        except RuntimeError as e:
            print(fs, seed, "failed", e); continue
        r = evaluate(mesh, hint, hseg, res); tun, _ = count_tunnels(mesh, res["tree"].labels, res["face_kind"])
        print(f"{fs} k{k} seed {seed}: agree {r['agree']:.3f} s/d/sp {r['recall_soma']:.2f}/{r['recall_dendrite']:.2f}/{r['recall_spine']:.2f} spines {r['spines']} dend {r['dendrites']} D13 {sum(r['mixed'].values())} tunnels {tun}", flush=True)
