"""Render spine bases, baseline vs a variant: the spines whose base labels differ most.

usage: python spike/render_bases.py <variant> [n]
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, Mesh, hint_labels

COL = {"soma": (0.85, 0.35, 0.3), "dendrite": (0.35, 0.55, 0.85), "spine": (0.95, 0.75, 0.2)}

variant = sys.argv[1]
n_show = int(sys.argv[2]) if len(sys.argv) > 2 else 3
mesh = Mesh()
hint, hseg = hint_labels(len(mesh.f))
kb = np.load(OUT / "kind_baseline.npy")
kv = np.load(OUT / f"kind_{variant}.npy")
pb = np.load(OUT / "parts_baseline.npy")
c = mesh.v[mesh.f].mean(1)
diff = (kb != kv) & ((kb == "spine") | (kv == "spine"))
# Group differing faces by the nearest baseline spine part (via the variant's spine part if none).
pv = np.load(OUT / f"parts_{variant}.npy")
cands = []
for p in np.unique(pv[kv == "spine"]):
    sel = pv == p
    centre = c[sel].mean(0)
    r = np.linalg.norm(c[sel] - centre, axis=1).max()
    near = np.linalg.norm(c - centre, axis=1) < 1.3 * r + 200
    gained = mesh.area[near & diff & (kv == "spine")].sum()
    if gained > 0:
        cands.append((gained, p, centre, r))
cands.sort(key=lambda t: -t[0])
fig, axes = plt.subplots(n_show, 2, figsize=(10, 5 * n_show), subplot_kw={"projection": "3d"})
axes = np.atleast_2d(axes)
for row, (gained, p, centre, r) in enumerate(cands[:n_show]):
    box = np.linalg.norm(c - centre, axis=1) < 1.6 * r + 300
    tri = mesh.v[mesh.f[box]]
    view_dir = centre - c[box].mean(0)  # look roughly from the spine side
    for col, (name, kinds) in enumerate((("baseline", kb), (variant, kv))):
        ax = axes[row, col]
        pc = Poly3DCollection(tri, facecolors=[COL[k] for k in kinds[box]], edgecolors="none", linewidths=0)
        # crude shading
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
        light = np.clip(0.45 + 0.55 * n @ np.array([0.4, 0.3, 0.86]), 0.2, 1.0)
        fc = np.array([COL[k] for k in kinds[box]]) * light[:, None]
        pc.set_facecolor(fc)
        ax.add_collection3d(pc)
        lo, hi = tri.reshape(-1, 3).min(0), tri.reshape(-1, 3).max(0)
        m = (hi - lo).max() / 2
        mid = (lo + hi) / 2
        ax.set_xlim(mid[0] - m, mid[0] + m); ax.set_ylim(mid[1] - m, mid[1] + m); ax.set_zlim(mid[2] - m, mid[2] + m)
        az = np.degrees(np.arctan2(view_dir[1], view_dir[0]))
        el = np.degrees(np.arctan2(view_dir[2], np.hypot(view_dir[0], view_dir[1])))
        ax.view_init(elev=el, azim=az)
        ax.set_axis_off()
        ax.set_title(f"{name}  (spine near {centre.round(0).astype(int).tolist()})", fontsize=9)
fig.suptitle("yellow spine / blue dendrite / red soma", fontsize=10)
fig.tight_layout()
out = OUT / f"bases_{variant}.png"
fig.savefig(out, dpi=110)
print(out, [(round(g / 1e6, 3), int(p)) for g, p, _, _ in cands[:n_show]])
