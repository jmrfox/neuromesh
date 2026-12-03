import sys, time, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *
from features import compute_features
mesh = Mesh()
F, T, _ = compute_features(mesh)
np.savez(OUT/"features.npz", **F)
hint, hseg = hint_labels(len(mesh.f))
print(f"{'feature':24s} {'soma':>8s} {'dend':>8s} {'spine':>8s}")
for k, x in F.items():
    print(f"{k:24s}", *[f"{np.median(x[hint==c]):8.3f}" for c in ("soma","dendrite","spine")])
