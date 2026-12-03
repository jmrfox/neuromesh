"""Render crops at given coordinates (e.g. re-review tunnel sites), baseline vs a variant.
usage: python spike/render_at.py <variant> <radius> x,y,z [x,y,z ...]"""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, Mesh
COL = {"soma": (0.9, 0.35, 0.3), "dendrite": (0.4, 0.6, 0.95), "spine": (1.0, 0.8, 0.2)}
variant, rad = sys.argv[1], float(sys.argv[2]); pts = [np.array(list(map(float, s.split(",")))) for s in sys.argv[3:]]
mesh = Mesh(); c = mesh.v[mesh.f].mean(1)
kinds = {n: np.load(OUT / f"kind_{n}.npy") for n in ("baseline", variant)}
fig, axes = plt.subplots(len(pts), 2, figsize=(10, 4.6 * len(pts)), subplot_kw={"projection": "3d"})
axes = np.atleast_2d(axes)
for r, p in enumerate(pts):
    box = np.linalg.norm(c - p, axis=1) < rad
    tri = mesh.v[mesh.f[box]]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    # view from the mean outward normal of the crop
    vd = (n * mesh.area[box][:, None]).sum(0); vd /= np.linalg.norm(vd) + 1e-12
    light = np.clip(0.55 + 0.45 * np.abs(n @ vd), 0.3, 1.0)
    for col, name in enumerate(("baseline", variant)):
        ax = axes[r, col]
        fc = np.array([COL[k] for k in kinds[name][box]]) * light[:, None]
        ax.add_collection3d(Poly3DCollection(tri, facecolors=fc, edgecolors="none"))
        ax.set_xlim(p[0] - rad, p[0] + rad); ax.set_ylim(p[1] - rad, p[1] + rad); ax.set_zlim(p[2] - rad, p[2] + rad)
        ax.view_init(elev=np.degrees(np.arcsin(np.clip(vd[2], -1, 1))), azim=np.degrees(np.arctan2(vd[1], vd[0])))
        ax.set_axis_off(); ax.set_title(f"{name} at {p.astype(int).tolist()}", fontsize=9)
fig.suptitle("re-review tunnel sites (thin, at spine feet). yellow spine / blue dendrite / red soma", fontsize=10)
fig.tight_layout(); out = OUT / f"tunnel_sites_{variant}.png"; fig.savefig(out, dpi=100); print(out)
