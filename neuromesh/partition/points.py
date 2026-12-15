"""Annotated points: labelled synapse points that guide the partition (D-21).

Each point names the section it belongs to (soma, a numbered dendrite or a
numbered spine).  The points lie a short distance off the membrane.  A point
farther from the surface than ``max_distance`` is an *outlier* and is ignored;
every other point is snapped to its nearest surface spot, and the face there is
a *seed* of its section.

The labels are then spread over the whole surface by a random walker
(harmonic label propagation, Grady 2006; Zhu, Ghahramani & Lafferty 2003): a
face's probability of belonging to a section is the chance that a random walk
from it reaches that section's seeds before any other seeds.  The walk moves
between neighbouring faces, and each step's conductance falls off at concave
creases and at jumps in thickness (log SDF), so the borders between sections
settle on spine necks and similar narrowings.  Every face's probability vector
is the conductance-weighted mean of its neighbours' (a harmonic function), so
the whole field is one sparse linear solve with one right-hand side per section.

Seeds are hard: every seed face keeps its section, so the result agrees with
every point that is not an outlier, except *unresolved* ones, reported with the
reason: a point whose nearest triangle already holds another section's point
(the mesh is coarser than the points' spacing), or one that would make a
separate piece of its section too small to be a part.  Spines without points
are given their own labels from the shape-based partition (``pseudo`` labels),
so they are not absorbed by a neighbouring section.
"""

from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree

from .topology import halfedges, label_components

SOMA, DENDRITE, SPINE = "soma", "dendrite", "spine"
DEFAULT_Z_SCALE = 13.917  # slice spacing / pixel size of the reference stack
DEFAULT_PIXEL_NM = 5.03
DEFAULT_MAX_DISTANCE = 50.0  # mesh units (pixels): ~250 nm at 5.03 nm/px
DEFAULT_TIE_DISTANCE = DEFAULT_Z_SCALE / 2  # a point's z is known to half a slice
DEFAULT_MIN_PIECE_FACES = 30  # a section's separate piece needs this many faces (as merge's min_faces)
DEFAULT_BETA = 10.0  # crease weight of the random walker's conductances
DEFAULT_GAMMA = 2.0  # thickness-jump weight
_CONVEX_FACTOR = 0.08  # as the graph cut: convex edges count 8% of their angle
PSEUDO_SEED_EROSION = 2  # pseudo seeds: faces at least this many rings inside a shape spine


class PointsError(ValueError):
    pass


@dataclass
class AnnotatedPoints:
    """Labelled points in mesh units, one section name per point."""

    xyz: np.ndarray  # (n, 3)
    names: list[str]  # raw object names, as in the file
    sections: list[str]  # normalized: "soma", "dendrite 3", "spine TS28", ...
    source: str = "<points>"

    def __len__(self) -> int:
        return len(self.xyz)

    @property
    def kinds(self) -> list[str]:
        return [section_kind(s) for s in self.sections]


def section_kind(section: str) -> str:
    return section.split(" ", 1)[0]


def normalize_section(name: str) -> str:
    """Section of an object name: soma, dendrite N or spine TS<N>.  Annotator notes
    such as "(V)" or "- maybe" are ignored."""
    low = name.lower()
    if "soma" in low:
        return SOMA
    m = re.search(r"dendrite\s*(\d+)", low)
    if m:
        return f"{DENDRITE} {int(m.group(1))}"
    m = re.search(r"\bts\s*(\d+)", low)
    if m:
        return f"{SPINE} TS{int(m.group(1))}"
    m = re.search(r"spine\s*(\d+)", low)
    if m:
        return f"{SPINE} {int(m.group(1))}"
    raise PointsError(f"cannot tell the section of {name!r} (expected soma, dendrite N, TS N or spine N)")


def read_points(path: str | Path, z_scale: float = DEFAULT_Z_SCALE) -> AnnotatedPoints:
    """Read a CSV with ``object_name`` and ``x_px``, ``y_px``, ``z_slice`` columns.

    Mesh units are pixels: x and y are used as they are and z is the slice index
    times ``z_scale`` (slice spacing over pixel size)."""
    path = Path(path)
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    need = {"object_name", "x_px", "y_px", "z_slice"}
    if not rows or not need <= set(rows[0]):
        raise PointsError(f"{path}: need columns {sorted(need)}")
    xyz = np.array([[float(r["x_px"]), float(r["y_px"]), float(r["z_slice"]) * z_scale] for r in rows])
    names = [r["object_name"].strip() for r in rows]
    return AnnotatedPoints(xyz, names, [normalize_section(n) for n in names], source=str(path))


# --------------------------------------------------------------------------- snapping


def _closest_on_triangles(p, a, b, c):
    """Closest points to ``p`` on triangles (a, b, c), all (n, 3) (Ericson, 5.1.5)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    out = np.empty_like(p)
    done = np.zeros(len(p), dtype=bool)

    def put(mask, val):
        m = mask & ~done
        out[m] = val[m]
        done[m] = True

    with np.errstate(divide="ignore", invalid="ignore"):
        put((d1 <= 0) & (d2 <= 0), a)
        put((d3 >= 0) & (d4 <= d3), b)
        put((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + (d1 / (d1 - d3))[:, None] * ab)
        put((d6 >= 0) & (d5 <= d6), c)
        put((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + (d2 / (d2 - d6))[:, None] * ac)
        put((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0),
            b + ((d4 - d3) / ((d4 - d3) + (d5 - d6)))[:, None] * (c - b))
        den = 1.0 / (va + vb + vc)
        put(np.ones(len(p), dtype=bool), a + ab * (vb * den)[:, None] + ac * (vc * den)[:, None])
    return out


@dataclass
class Snap:
    face: np.ndarray  # nearest face per point
    position: np.ndarray  # nearest surface spot per point
    distance: np.ndarray
    outside: np.ndarray  # bool: the point lies on the outer side of its face
    candidates: list = field(default_factory=list)  # per point: faces within the snap tolerance


def snap_points(vertices: np.ndarray, faces: np.ndarray, xyz: np.ndarray, tol: float = 1e-9) -> Snap:
    """Exact nearest surface spot of each point (no spatial-index dependency beyond scipy).

    ``candidates`` lists, per point, every face whose distance is within ``tol`` (relative
    to the mesh size) of the nearest: a point nearest to an edge or vertex touches several."""
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    P = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    tree = cKDTree(V)
    edge = np.linalg.norm(V[F] - V[F[:, [1, 2, 0]]], axis=2).max()
    nv = len(V)
    vf = sp.csr_matrix((np.ones(F.size), (F.reshape(-1), np.repeat(np.arange(len(F)), 3))), shape=(nv, len(F)))
    r, _ = tree.query(P)
    scale = float(np.ptp(V, axis=0).max()) or 1.0
    face = np.zeros(len(P), dtype=np.int64)
    pos = np.zeros_like(P)
    dist = np.zeros(len(P))
    cands = []
    for i, p in enumerate(P):
        # Any face holding the nearest spot has a vertex within r + longest edge.
        vs = tree.query_ball_point(p, r[i] + edge)
        fs = np.unique(vf[vs].indices)
        q = _closest_on_triangles(np.repeat(p[None], len(fs), 0), V[F[fs, 0]], V[F[fs, 1]], V[F[fs, 2]])
        d = np.linalg.norm(q - p, axis=1)
        j = int(np.argmin(d))
        face[i], pos[i], dist[i] = fs[j], q[j], d[j]
        cands.append(fs[d <= d[j] + tol * scale])
    n = np.cross(V[F[face, 1]] - V[F[face, 0]], V[F[face, 2]] - V[F[face, 0]])
    outside = np.einsum("ij,ij->i", P - pos, n) > 0
    return Snap(face, pos, dist, outside, cands)


# --------------------------------------------------------------------------- random walker


def conductances(vertices: np.ndarray, faces: np.ndarray, twin: np.ndarray, sdf: np.ndarray,
                 beta: float = DEFAULT_BETA, gamma: float = DEFAULT_GAMMA):
    """(face_a, face_b, conductance) for every interior edge.

    Base: shared edge length over centroid distance (a mesh-resolution independent
    discretization of diffusion on the surface), times exp(-beta * crease) with crease =
    dihedral angle / pi (convex edges scaled by 0.08, as in the graph cut, so concave
    creases block the walk) and exp(-gamma * |log SDF difference|)."""
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]
    h = np.arange(len(twin))
    keep = (twin >= 0) & (h < twin)
    h1, h2 = h[keep], twin[keep]
    fa, fb = h1 // 3, h2 // 3
    ang = np.arccos(np.clip(np.einsum("ij,ij->i", n[fa], n[fb]), -1.0, 1.0)) / math.pi
    src, tgt = halfedges(F)
    opp = F[fb, (h2 % 3 + 2) % 3]
    convex = np.einsum("ij,ij->i", n[fa], V[opp] - V[src[h1]]) < 0
    crease = np.where(convex, _CONVEX_FACTOR * ang, ang)
    logs = np.log(np.maximum(np.asarray(sdf, dtype=np.float64), 1e-6))
    elen = np.linalg.norm(V[src[h1]] - V[tgt[h1]], axis=1)
    cen = V[F].mean(axis=1)
    cd = np.maximum(np.linalg.norm(cen[fa] - cen[fb], axis=1), 1e-12)
    w = elen / cd * np.exp(-beta * crease - gamma * np.abs(logs[fa] - logs[fb]))
    return fa, fb, np.maximum(w, 1e-300)


def random_walker(n_faces: int, fa: np.ndarray, fb: np.ndarray, w: np.ndarray,
                  seed_faces: np.ndarray, seed_labels: np.ndarray, n_labels: int) -> np.ndarray:
    """Probability (n_faces, n_labels) that a walk from each face first reaches each label's seeds.

    Solves L_UU X = -L_US M (Dirichlet problem of the graph Laplacian) with one sparse LU
    factorization.  A face in a piece of the surface no seed can reach gets all zeros."""
    seed_faces = np.asarray(seed_faces, dtype=np.int64)
    seed_labels = np.asarray(seed_labels, dtype=np.int64)
    W = sp.coo_matrix((np.r_[w, w], (np.r_[fa, fb], np.r_[fb, fa])), shape=(n_faces, n_faces)).tocsr()
    L = (sp.diags(np.asarray(W.sum(axis=1)).ravel()) - W).tocsr()
    is_seed = np.zeros(n_faces, dtype=bool)
    is_seed[seed_faces] = True
    U = np.flatnonzero(~is_seed)
    M = sp.csr_matrix((np.ones(len(seed_faces)), (np.arange(len(seed_faces)), seed_labels)),
                      shape=(len(seed_faces), n_labels))
    P = np.zeros((n_faces, n_labels))
    P[seed_faces, seed_labels] = 1.0
    if len(U):
        Luu = L[U][:, U].tocsc()
        # tiny diagonal shift: keeps unreachable pieces (no seed) solvable; their walks give ~0
        Luu = Luu + sp.identity(len(U), format="csc") * (1e-12 * float(np.abs(L.diagonal()).mean()))
        B = -(L[U][:, seed_faces] @ M).toarray()
        P[U] = spla.splu(Luu).solve(B)
    return np.clip(P, 0.0, 1.0)


# --------------------------------------------------------------------------- guidance


@dataclass
class Guidance:
    """Result of spreading the point labels over the surface."""

    labels: np.ndarray  # per face: index into ``names`` (annotated sections first, then pseudo spines)
    names: list[str]  # label names; pseudo spines are "unannotated spine N"
    n_annotated: int  # labels below this index are annotated sections
    seed_section: np.ndarray  # per face: annotated section index of a seed face, else -1
    confidence: np.ndarray  # per face: probability of its label
    snap: Snap  # nearest surface spot per point
    used: np.ndarray  # per point: within max_distance (not an outlier)
    point_section: np.ndarray  # per point: annotated section index (-1 for an outlier)
    seed_face: np.ndarray  # per point: the face it seeds (its nearest, or its section's within the tie distance)
    seed_position: np.ndarray  # per point: the surface spot it seeds
    resnapped: list[int] = field(default_factory=list)  # points seeded on their section's main piece (near-ties)
    unresolved: dict[int, str] = field(default_factory=dict)  # point -> why it cannot be honoured (not a seed)
    split_sections: dict[str, int] = field(default_factory=dict)  # section -> pieces, if its seeds lie in 2+
    islands_moved: int = 0
    seed_conflicts: int = 0  # faces two sections' points both snapped to (the first kept it)

    def section_name(self, i: int) -> str | None:
        return self.names[i] if 0 <= i < self.n_annotated else None


def guide_labels(
    vertices: np.ndarray,
    faces: np.ndarray,
    twin: np.ndarray,
    sdf: np.ndarray,
    points: AnnotatedPoints,
    *,
    shape_labels: np.ndarray | None = None,
    shape_kinds: list[str] | None = None,
    max_distance: float = DEFAULT_MAX_DISTANCE,
    tie_distance: float = DEFAULT_TIE_DISTANCE,
    beta: float = DEFAULT_BETA,
    gamma: float = DEFAULT_GAMMA,
    snap: Snap | None = None,
    holdout: np.ndarray | None = None,
    min_piece_faces: int = DEFAULT_MIN_PIECE_FACES,
    max_rounds: int = 8,
) -> Guidance:
    """Spread the points' sections over the surface (random walker), then keep every
    section to the pieces that hold its seeds.

    A point seeds the face nearest to it.  If that leaves it in a piece of its section
    apart from the section's main piece (the one holding most of its points), and the
    main piece is no more than ``tie_distance`` farther away than the nearest surface,
    the point seeds the main piece's nearest spot instead and the labels are spread
    again: such a point sits between two surfaces, closer to one only within its own
    localization error (half a slice in z).  Points farther from their main piece keep
    their own piece: the section then has several parts, unless that piece has fewer
    than ``min_piece_faces`` faces: too small to be a compartment, it is dropped and the
    point is *unresolved*.  A point whose nearest triangles all hold a point of another
    section (the mesh is coarser than the two points' spacing) is unresolved too.
    Unresolved points are reported with the reason and seed nothing.

    ``shape_labels``/``shape_kinds``: a shape-based partition; its spine parts that hold
    no used point get their own (pseudo) labels, seeded on faces at least
    ``PSEUDO_SEED_EROSION`` rings inside them.  ``holdout`` (bool per point): points not
    used as seeds (for cross-validation)."""
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    nF = len(F)
    if snap is None:
        snap = snap_points(V, F, points.xyz)
    used = snap.distance <= max_distance
    if not used.any():
        raise PointsError(f"no point lies within {max_distance:g} of the surface")
    names = sorted({points.sections[i] for i in np.flatnonzero(used)}, key=_section_order)
    n_annotated = len(names)
    index = {s: k for k, s in enumerate(names)}
    point_section = np.array([index.get(s, -1) if u else -1 for s, u in zip(points.sections, used)])
    seeding = used if holdout is None else used & ~np.asarray(holdout, dtype=bool)
    seed_cands = list(snap.candidates)
    seed_face = snap.face.copy()
    seed_pos = snap.position.copy()
    # Spines without points: their own labels, from the shape partition.
    pseudo: list[np.ndarray] = []
    if shape_labels is not None and shape_kinds is not None:
        shape_labels = np.asarray(shape_labels, dtype=np.int64)
        hit = set(shape_labels[snap.face[used]].tolist())
        fa_, fb_ = _face_pairs(twin)
        for part, kind in enumerate(shape_kinds):
            if kind != SPINE or part in hit:
                continue
            inside = shape_labels == part
            for _ in range(PSEUDO_SEED_EROSION):
                border = np.zeros(nF, dtype=bool)
                cut = inside[fa_] != inside[fb_]
                border[fa_[cut]] = True
                border[fb_[cut]] = True
                inside &= ~border
            if inside.any():
                pseudo.append(np.flatnonzero(inside))
    names += [f"unannotated spine {k + 1}" for k in range(len(pseudo))]
    fa, fb, w = conductances(V, F, twin, sdf, beta=beta, gamma=gamma)
    resnapped: list[int] = []
    unresolved: dict[int, str] = {}
    for _ in range(max_rounds):
        seed_section = np.full(nF, -1, dtype=np.int64)
        conflicts = 0
        active = seeding.copy()
        active[list(unresolved)] = False
        # Points of a section with more points claim shared triangles first.
        order = np.flatnonzero(active)
        counts = np.bincount(point_section[order], minlength=n_annotated)
        order = order[np.argsort(-counts[point_section[order]], kind="stable")]
        for i in order.tolist():
            mine = 0
            for f in seed_cands[i]:
                if seed_section[f] not in (-1, point_section[i]):
                    conflicts += 1
                    continue
                seed_section[f] = point_section[i]
                mine += 1
            if mine == 0:
                other = names[seed_section[seed_cands[i][0]]]
                unresolved[i] = f"its nearest mesh triangle holds a point of {other} (the mesh is coarser than the points' spacing)"
                active[i] = False
        seed_faces = list(np.flatnonzero(seed_section >= 0))
        seed_labels = list(seed_section[seed_faces])
        for k, fs in enumerate(pseudo):
            fs = fs[seed_section[fs] < 0]
            seed_faces += fs.tolist()
            seed_labels += [n_annotated + k] * len(fs)
        P = random_walker(nF, fa, fb, w, np.asarray(seed_faces), np.asarray(seed_labels), len(names))
        labels = P.argmax(axis=1)
        sf = np.asarray(seed_faces, dtype=np.int64)
        labels[sf] = np.asarray(seed_labels)
        labels, moved = _keep_seeded_pieces(twin, labels, sf, fa, fb)
        if tie_distance <= 0:
            break
        again = _resnap_strays(V, F, twin, labels, points.xyz, snap, active, point_section, seed_face,
                               seed_pos, seed_cands, tie_distance)
        dropped = _small_strays(twin, labels, active, point_section, seed_face, min_piece_faces)
        for i, size in dropped.items():
            unresolved[i] = (f"it would make a piece of {size} faces apart from the rest of its section, "
                             f"too small to be a part (under {min_piece_faces} faces)")
        if not again and not dropped:
            break
        resnapped += again
    n, comp = label_components(twin, labels)
    split: dict[str, int] = {}
    for k in range(n_annotated):
        pcs = {int(comp[seed_face[i]]) for i in np.flatnonzero(active & (point_section == k))}
        if len(pcs) > 1:
            split[names[k]] = len(pcs)
    conf = P[np.arange(nF), labels]
    return Guidance(labels, names, n_annotated, seed_section, conf, snap, used, point_section, seed_face,
                    seed_pos, resnapped=sorted(set(resnapped) - set(unresolved)), unresolved=unresolved,
                    split_sections=split, islands_moved=moved, seed_conflicts=conflicts)


def _main_pieces(comp, active, point_section, seed_face):
    """Per section: its main piece (most points; ties: the bigger piece) and its points' pieces."""
    size = np.bincount(comp)
    out = {}
    for k in np.unique(point_section[active]).tolist():
        mine = np.flatnonzero(active & (point_section == k))
        pc = comp[seed_face[mine]]
        vals, cnt = np.unique(pc, return_counts=True)
        out[k] = (vals[np.lexsort((size[vals], cnt))[-1]], mine, pc)
    return out


def _small_strays(twin, labels, active, point_section, seed_face, min_faces):
    """Points whose piece lies apart from their section's main piece and has fewer than
    ``min_faces`` faces: point -> piece size.  Marks them inactive."""
    n, comp = label_components(twin, labels)
    size = np.bincount(comp)
    out = {}
    for k, (main, mine, pc) in _main_pieces(comp, active, point_section, seed_face).items():
        for i, c in zip(mine.tolist(), pc.tolist()):
            if c != main and size[c] < min_faces:
                out[i] = int(size[c])
                active[i] = False
    return out


def _resnap_strays(V, F, twin, labels, xyz, snap, seeding, point_section, seed_face, seed_pos, seed_cands, tie):
    """Re-seed points that sit in a stray piece of their section on the section's main
    piece, where that is within ``tie`` of their nearest distance.  Updates the seed
    arrays in place; returns the points moved."""
    n, comp = label_components(twin, labels)
    moved = []
    for k in np.unique(point_section[seeding]).tolist():
        mine = np.flatnonzero(seeding & (point_section == k))
        pc = comp[seed_face[mine]]
        if len(np.unique(pc)) < 2:
            continue
        vals, cnt = np.unique(pc, return_counts=True)
        size = np.bincount(comp)[vals]
        main = vals[np.lexsort((size, cnt))[-1]]
        mf = np.flatnonzero(comp == main)
        for i in mine[pc != main].tolist():
            q = _closest_on_triangles(np.repeat(xyz[i][None], len(mf), 0), V[F[mf, 0]], V[F[mf, 1]], V[F[mf, 2]])
            d = np.linalg.norm(q - xyz[i], axis=1)
            j = int(np.argmin(d))
            if d[j] <= snap.distance[i] + tie:
                seed_face[i], seed_pos[i] = mf[j], q[j]
                seed_cands[i] = mf[d <= d[j] + 1e-9 * float(np.ptp(V, axis=0).max())]
                moved.append(i)
    return moved


def _section_order(s: str):
    kind, _, rest = s.partition(" ")
    num = re.sub(r"\D", "", rest)
    return ({SOMA: 0, DENDRITE: 1, SPINE: 2}.get(kind, 3), int(num) if num else -1, rest)


def _face_pairs(twin: np.ndarray):
    h = np.arange(len(twin))
    keep = (twin >= 0) & (h < twin)
    return h[keep] // 3, twin[keep] // 3


def _keep_seeded_pieces(twin, labels, seed_faces, fa, fb):
    """Every connected piece of a label holds one of its seeds: a piece without one
    (an island the argmax left behind) joins the neighbouring label it shares the most
    boundary with.  Returns (labels, faces moved)."""
    labels = labels.copy()
    moved = 0
    for _ in range(100):
        n, comp = label_components(twin, labels)
        seeded = np.zeros(n, dtype=bool)
        seeded[comp[seed_faces]] = True
        if seeded.all():
            break
        cut = labels[fa] != labels[fb]
        a, b = comp[fa[cut]], comp[fb[cut]]
        pairs = np.concatenate([np.stack([a, b], 1), np.stack([b, a], 1)])
        lab_of_comp = np.zeros(n, dtype=np.int64)
        lab_of_comp[comp] = labels
        target = {}
        if len(pairs):
            u, c = np.unique(pairs, axis=0, return_counts=True)
            for (x, y), k in zip(u.tolist(), c.tolist()):
                if not seeded[x] and (x not in target or k > target[x][1]):
                    target[x] = (y, k)
        if not target:
            break
        for x, (y, _) in target.items():
            sel = comp == x
            labels[sel] = lab_of_comp[y]
            moved += int(sel.sum())
    return labels, moved


def holdout_accuracy(vertices, faces, twin, sdf, points: AnnotatedPoints, *, folds: int = 5, seed: int = 0,
                     **kwargs) -> tuple[float, dict]:
    """K-fold cross-validation: hide each fold's points, spread the rest, and count the
    hidden points that land on their own section.  Measures how well the label field
    generalizes between points (the full run agrees with every point by construction)."""
    snap = kwargs.pop("snap", None) or snap_points(vertices, faces, points.xyz)
    used = snap.distance <= kwargs.get("max_distance", DEFAULT_MAX_DISTANCE)
    idx = np.flatnonzero(used)
    rng = np.random.default_rng(seed)
    fold = np.empty(len(points), dtype=np.int64)
    fold[idx] = rng.permutation(len(idx)) % folds
    right, total = 0, 0
    confusions: dict = {}
    for k in range(folds):
        hold = used & (fold == k)
        g = guide_labels(vertices, faces, twin, sdf, points, snap=snap, holdout=hold, **kwargs)
        for i in np.flatnonzero(hold):
            got = g.names[g.labels[snap.face[i]]]  # (strict nearest spot: no tie allowance)
            want = points.sections[i]
            total += 1
            if got == want:
                right += 1
            else:
                confusions[(want, got)] = confusions.get((want, got), 0) + 1
    return right / max(total, 1), confusions
