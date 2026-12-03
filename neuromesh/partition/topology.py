"""Halfedge-style connectivity for closed triangle meshes, built with numpy.

Halfedge ``h`` belongs to face ``h // 3`` and runs from ``faces[f, k]`` to
``faces[f, (k + 1) % 3]`` where ``k = h % 3``.  ``twin[h]`` is the opposite
halfedge in the neighbouring face (``-1`` on a boundary).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components


def halfedges(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (source, target) vertex arrays, one entry per halfedge."""
    faces = np.asarray(faces, dtype=np.int64)
    src = faces.reshape(-1)
    tgt = faces[:, [1, 2, 0]].reshape(-1)
    return src, tgt


def twin_halfedges(faces: np.ndarray, n_vertices: int | None = None) -> np.ndarray:
    """Opposite halfedge for every halfedge, or -1 where there is none.

    Raises ``ValueError`` if a directed edge appears more than once (the mesh
    is non-manifold or inconsistently wound).
    """
    src, tgt = halfedges(faces)
    if n_vertices is None:
        n_vertices = int(faces.max()) + 1 if len(faces) else 0
    n = np.int64(n_vertices)
    key = src * n + tgt
    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    if len(sorted_key) > 1 and np.any(sorted_key[1:] == sorted_key[:-1]):
        raise ValueError("duplicate directed edge: mesh is non-manifold or inconsistently wound")
    rev = tgt * n + src
    pos = np.searchsorted(sorted_key, rev)
    pos_clipped = np.minimum(pos, len(sorted_key) - 1)
    found = sorted_key[pos_clipped] == rev
    twin = np.full(len(key), -1, dtype=np.int64)
    twin[found] = order[pos_clipped[found]]
    return twin


def face_neighbors(twin: np.ndarray) -> np.ndarray:
    """(n_faces, 3) array: face across each edge of each face (-1 on boundary)."""
    nb = np.where(twin >= 0, twin // 3, -1)
    return nb.reshape(-1, 3)


def face_adjacency_matrix(twin: np.ndarray, mask: np.ndarray | None = None) -> sp.csr_matrix:
    """Sparse symmetric face adjacency (edge-sharing), optionally restricted to ``mask`` edges."""
    n_faces = len(twin) // 3
    h = np.arange(len(twin))
    keep = (twin >= 0) & (h < twin)
    if mask is not None:
        keep &= mask
    a = h[keep] // 3
    b = twin[keep] // 3
    data = np.ones(2 * len(a), dtype=np.int8)
    return sp.csr_matrix(
        (data, (np.concatenate([a, b]), np.concatenate([b, a]))), shape=(n_faces, n_faces)
    )


def label_components(twin: np.ndarray, labels: np.ndarray) -> tuple[int, np.ndarray]:
    """Split every label into edge-connected pieces. Returns (count, component id per face)."""
    same = np.zeros(len(twin), dtype=bool)
    valid = twin >= 0
    hf = np.arange(len(twin)) // 3
    same[valid] = labels[hf[valid]] == labels[twin[valid] // 3]
    adj = face_adjacency_matrix(twin, mask=same)
    return connected_components(adj, directed=False)


@dataclass
class Loop:
    """A closed boundary loop: ordered vertices and the halfedges (in the
    owning side's faces) that run ``vertices[i] -> vertices[i+1]``."""

    vertices: np.ndarray
    halfedges: np.ndarray


class NonSimpleLoopError(ValueError):
    """A boundary visits the same vertex twice (pinch) or does not close."""


def trace_loops(hes: np.ndarray, src: np.ndarray, tgt: np.ndarray) -> list[Loop]:
    """Chain boundary halfedges ``hes`` into closed loops.

    Every source vertex must start exactly one of the halfedges; otherwise the
    boundary is pinched and ``NonSimpleLoopError`` is raised.
    """
    hes = np.asarray(hes, dtype=np.int64)
    if len(hes) == 0:
        return []
    s = src[hes]
    t = tgt[hes]
    if len(np.unique(s)) != len(s):
        raise NonSimpleLoopError("boundary is pinched: a vertex starts two boundary edges")
    order = np.argsort(s)
    s_sorted = s[order]
    pos = np.searchsorted(s_sorted, t)
    pos = np.minimum(pos, len(s_sorted) - 1)
    if not np.all(s_sorted[pos] == t):
        raise NonSimpleLoopError("boundary does not close")
    nxt = order[pos]  # index (into hes) of the halfedge following each halfedge
    visited = np.zeros(len(hes), dtype=bool)
    loops: list[Loop] = []
    for start in range(len(hes)):
        if visited[start]:
            continue
        idx = []
        cur = start
        while not visited[cur]:
            visited[cur] = True
            idx.append(cur)
            cur = nxt[cur]
        if cur != start:
            raise NonSimpleLoopError("boundary does not close")
        idx = np.asarray(idx)
        loops.append(Loop(vertices=s[idx], halfedges=hes[idx]))
    return loops


def boundary_loops(faces: np.ndarray) -> list[Loop]:
    """Boundary loops of an open triangle mesh (halfedges without a twin)."""
    twin = twin_halfedges(faces)
    src, tgt = halfedges(faces)
    return trace_loops(np.flatnonzero(twin < 0), src, tgt)


def vertex_face_incidence(faces: np.ndarray, n_vertices: int) -> sp.csr_matrix:
    """Sparse (n_vertices, n_faces) incidence matrix."""
    n_faces = len(faces)
    rows = np.asarray(faces, dtype=np.int64).reshape(-1)
    cols = np.repeat(np.arange(n_faces), 3)
    return sp.csr_matrix(
        (np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_vertices, n_faces)
    )
