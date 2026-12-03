"""Label-free metric: tunnels (genus) left in soma/dendrite parts (ground truth: tunnels only in spines).

Pinch-robust patch genus: every vertex is split into one copy per face fan of the
patch, then chi = V - E + F and boundary loops are counted on the split surface,
g = (2c - b - chi) / 2.

usage: python spike/tunnels.py [variant ...]   (default: every variant in results.json)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components


def patch_genus_robust(faces: np.ndarray, twin: np.ndarray, sel: np.ndarray) -> int:
    """Genus of the patch of faces ``sel`` (bool per face) of a closed mesh with halfedge ``twin``."""
    fid = np.flatnonzero(sel)
    if len(fid) == 0:
        return 0
    n_f = len(faces)
    # local corner / halfedge ids: 3 * local face + k
    loc = np.full(n_f, -1, dtype=np.int64)
    loc[fid] = np.arange(len(fid))
    h = (3 * fid[:, None] + np.arange(3)).ravel()  # global halfedges of the patch
    hl = np.arange(len(h))  # local ids
    t = twin[h]
    inside = (t >= 0) & sel[np.maximum(t, 0) // 3]
    tl = np.where(inside, 3 * loc[np.maximum(t, 0) // 3] + np.maximum(t, 0) % 3, -1)
    nxt = lambda x: 3 * (x // 3) + (x % 3 + 1) % 3  # noqa: E731
    # Corner x is the corner at the source of halfedge x.  Across an interior edge h|t:
    # src(h) == tgt(t) -> corner h ~ corner nxt(t);  tgt(h) == src(t) -> corner nxt(h) ~ corner t.
    a = np.r_[hl[inside], nxt(hl[inside])]
    b = np.r_[nxt(tl[inside]), tl[inside]]
    n_c = len(h)
    C = sp.coo_matrix((np.ones(len(a)), (a, b)), shape=(n_c, n_c))
    n_v, vcls = connected_components(C, directed=False)
    n_int = int(inside.sum()) // 2
    n_bnd = int((~inside).sum())
    E = n_int + n_bnd
    F = len(fid)
    chi = n_v - E + F
    # face components
    fa = hl[inside] // 3
    fb = tl[inside] // 3
    n_comp, _ = connected_components(sp.coo_matrix((np.ones(len(fa)), (fa, fb)), shape=(F, F)), directed=False)
    # boundary loops: boundary halfedge -> the boundary halfedge leaving its target corner class
    bh = hl[~inside]
    if len(bh):
        start_cls = vcls[bh]  # class of source corner
        end_cls = vcls[nxt(bh)]  # class of target corner
        order = np.full(n_v, -1, dtype=np.int64)
        order[start_cls] = np.arange(len(bh))  # unique on a manifold split surface
        succ = order[end_cls]
        P = sp.coo_matrix((np.ones(len(bh)), (np.arange(len(bh)), succ)), shape=(len(bh), len(bh)))
        n_loops, _ = connected_components(P, directed=True, connection="weak")
    else:
        n_loops = 0
    return int(round((2 * n_comp - n_loops - chi) / 2))


def _selftest():
    from neuromesh.partition.topology import twin_halfedges
    import trimesh

    # bowtie: two triangles sharing one vertex, inside a larger closed mesh is not needed: twin all -1
    f = np.array([[0, 1, 2], [0, 3, 4]])
    assert patch_genus_robust(f, np.full(6, -1), np.ones(2, bool)) == 0
    tor = trimesh.creation.torus(major_radius=2, minor_radius=0.5)
    tf = np.asarray(tor.faces)
    tw = twin_halfedges(tf, len(tor.vertices))
    assert patch_genus_robust(tf, tw, np.ones(len(tf), bool)) == 1
    sph = trimesh.creation.icosphere(3)
    sf = np.asarray(sph.faces)
    sw = twin_halfedges(sf, len(sph.vertices))
    assert patch_genus_robust(sf, sw, np.ones(len(sf), bool)) == 0
    # sphere patch: a disk plus a face touching it at one vertex only -> 0
    c = sph.triangles_center
    disk = c[:, 2] > 0.5
    vdisk = set(sf[disk].ravel())
    touch = [i for i in range(len(sf)) if not disk[i] and len(set(sf[i]) & vdisk) == 1]
    sel = disk.copy()
    sel[touch[0]] = True
    assert patch_genus_robust(sf, sw, sel) == 0, patch_genus_robust(sf, sw, sel)
    # torus with a hole: still genus 1
    sel = np.ones(len(tf), bool)
    sel[:3] = False
    assert patch_genus_robust(tf, tw, sel) == 1
    print("selftest ok")


def count_tunnels(mesh, parts: np.ndarray, kinds: np.ndarray) -> tuple[int, list]:
    per = []
    for p in np.unique(parts):
        sel = parts == p
        k = kinds[np.flatnonzero(sel)[0]]
        if k == "spine":
            continue
        g = patch_genus_robust(mesh.f, mesh.twin, sel)
        if g:
            per.append((int(p), str(k), g))
    return sum(g for *_, g in per), per


if __name__ == "__main__":
    _selftest()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import OUT, Mesh

    mesh = Mesh()
    tpath = OUT / "tunnels.json"
    results = json.loads(tpath.read_text()) if tpath.exists() else {}
    names = sys.argv[1:] or sorted(p.stem[5:] for p in OUT.glob("kind_*.npy"))
    import trimesh

    print("input genus", (2 - (len(mesh.v) - len(mesh.f) * 3 // 2 + len(mesh.f))) // 2)
    for name in names:
        parts = np.load(OUT / f"parts_{name}.npy")
        kinds = np.load(OUT / f"kind_{name}.npy")
        total, per = count_tunnels(mesh, parts, kinds)
        results[name] = {"tunnels_nonspine": total, "tunnels_per_part": per}
        print(name, total, per, flush=True)
    tpath.write_text(json.dumps(results, indent=1))
