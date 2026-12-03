"""Anatomy-aware segment merging and part labelling.

``merge_segments`` is a close port of neuromesh-cgal's ``segment_merge.hpp``:
union-find passes that absorb tiny islands (``artifact``), neck/bridge slivers
(``bridge``) and thick leaf stubs (``leaf_stub``), while thin end segments are
kept as spines.

``regularize_parts`` is new.  Closed parts with one shared cap per cut need
every boundary between parts to be one simple loop separating exactly two
parts, and the parts to form a tree.  It removes pinches and triple junctions
by moving a few faces, and merges parts only where that is not enough.

``label_parts`` names each final part soma, dendrite or spine.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from .topology import (
    NonSimpleLoopError,
    halfedges,
    label_components,
    trace_loops,
    vertex_face_incidence,
)

DEFAULT_MIN_FACES = 30
DEFAULT_MIN_SPINE_FACES = 10
DEFAULT_BRIDGE_MAX_FACES = 250
DEFAULT_SPINE_SDF_PERCENTILE = 80.0
DEFAULT_MAX_PASSES = 64


@dataclass
class MergeOptions:
    min_faces: int = DEFAULT_MIN_FACES
    min_spine_faces: int = DEFAULT_MIN_SPINE_FACES
    bridge_max_faces: int = DEFAULT_BRIDGE_MAX_FACES
    spine_sdf_percentile: float = DEFAULT_SPINE_SDF_PERCENTILE
    soma_id: int | None = None
    max_passes: int = DEFAULT_MAX_PASSES
    soma_rule: str = "faces"  # "faces" (C++) or "thick_area"


@dataclass
class MergeRecord:
    source: int
    target: int
    rule: str


@dataclass
class MergeResult:
    labels: np.ndarray  # compact segment id per face
    segments_before: int
    segments_after: int
    soma_segment: int  # compact id of the soma segment
    spine_sdf_threshold: float
    merges: list[MergeRecord] = field(default_factory=list)


@dataclass
class SegmentInfo:
    id: int
    face_count: int
    median_sdf: float
    neighbors: dict[int, int]  # neighbour id -> shared edge count, ascending ids
    area: float = 0.0

    @property
    def degree(self) -> int:
        return len(self.neighbors)


class UnionFind:
    def __init__(self, n: int):
        self.parent = np.arange(n)
        self.rank = np.zeros(n, dtype=np.int64)

    def find(self, x: int) -> int:
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return int(x)

    def roots(self) -> np.ndarray:
        p = self.parent
        while True:
            q = p[p]
            if np.array_equal(q, p):
                return p.copy()
            p[:] = q

    def unite(self, target: int, source: int) -> None:
        t, s = self.find(target), self.find(source)
        if t == s:
            return
        if self.rank[t] < self.rank[s]:
            t, s = s, t
        self.parent[s] = t
        if self.rank[t] == self.rank[s]:
            self.rank[t] += 1


def _medians(labels: np.ndarray, values: np.ndarray, n: int) -> np.ndarray:
    order = np.lexsort((values, labels))
    lab = labels[order]
    val = values[order]
    starts = np.searchsorted(lab, np.arange(n), side="left")
    ends = np.searchsorted(lab, np.arange(n), side="right")
    cnt = ends - starts
    med = np.zeros(n)
    has = cnt > 0
    lo = starts + (cnt - 1) // 2
    hi = starts + cnt // 2
    med[has] = 0.5 * (val[lo[has]] + val[hi[has]])
    return med


def _boundary_pairs(labels: np.ndarray, twin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Undirected label pairs (a < b) with their shared edge count."""
    h = np.arange(len(twin))
    ok = (twin >= 0) & (h < twin)
    la = labels[h[ok] // 3]
    lb = labels[twin[ok] // 3]
    diff = la != lb
    pa = np.minimum(la[diff], lb[diff])
    pb = np.maximum(la[diff], lb[diff])
    if len(pa) == 0:
        return np.zeros((0, 2), dtype=np.int64), np.zeros(0, dtype=np.int64)
    pairs, counts = np.unique(np.stack([pa, pb], axis=1), axis=0, return_counts=True)
    return pairs, counts


def build_segment_stats(
    labels: np.ndarray, sdf: np.ndarray, twin: np.ndarray, face_areas: np.ndarray | None = None
) -> list[SegmentInfo]:
    n = int(labels.max()) + 1
    counts = np.bincount(labels, minlength=n)
    areas = np.bincount(labels, weights=face_areas, minlength=n) if face_areas is not None else counts
    med = _medians(labels, sdf, n)
    pairs, ecount = _boundary_pairs(labels, twin)
    nbrs: dict[int, dict[int, int]] = defaultdict(dict)
    for (a, b), c in zip(pairs.tolist(), ecount.tolist()):
        nbrs[a][b] = c
        nbrs[b][a] = c
    stats = []
    for i in np.flatnonzero(counts):
        i = int(i)
        stats.append(
            SegmentInfo(i, int(counts[i]), float(med[i]), dict(sorted(nbrs[i].items())), float(areas[i]))
        )
    return stats


def compute_percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    v = np.sort(np.asarray(values, dtype=np.float64))
    if len(v) == 1:
        return float(v[0])
    p = min(max(percentile, 0.0), 100.0)
    rank = p / 100.0 * (len(v) - 1)
    lo, hi = int(np.floor(rank)), int(np.ceil(rank))
    return float(v[lo] + (rank - lo) * (v[hi] - v[lo]))


def detect_soma(stats: list[SegmentInfo], rule: str = "faces") -> int:
    """Soma segment: the largest by face count (C++ rule, ``rule="faces"``) or by
    area x median SDF (``rule="thick_area"``: big *and* thick, robust to uneven
    triangle sizes)."""
    soma, best = 0, -1.0
    for s in stats:
        score = s.face_count if rule == "faces" else s.area * max(s.median_sdf, 1e-12)
        if score > best:
            best, soma = score, s.id
    return soma


def is_spine_leaf(info: SegmentInfo, threshold: float, min_spine_faces: int) -> bool:
    return info.degree == 1 and info.median_sdf < threshold and info.face_count >= min_spine_faces


def is_bridge(info: SegmentInfo, by_id: dict[int, SegmentInfo], bridge_max_faces: int, soma: int) -> bool:
    if info.face_count >= bridge_max_faces or info.degree < 2:
        return False
    large = 0
    has_soma = False
    for nid in info.neighbors:
        if nid == soma:
            has_soma = True
        nb = by_id.get(nid)
        if nb is not None and nb.face_count > bridge_max_faces:
            large += 1
    return large >= 2 or has_soma


def choose_neighbor_by_boundary(info: SegmentInfo, by_id, candidates: list[int]) -> int:
    best = candidates[0]
    best_edges = 0
    best_delta = np.inf
    for c in candidates:
        edges = info.neighbors.get(c, 0)
        nb = by_id.get(c)
        delta = abs(nb.median_sdf - info.median_sdf) if nb is not None else np.inf
        if edges > best_edges or (edges == best_edges and delta < best_delta):
            best, best_edges, best_delta = c, edges, delta
    return best


def choose_bridge_target(info: SegmentInfo, by_id, soma: int) -> int:
    candidates = [n for n in info.neighbors if n != info.id]
    if soma in candidates and len(candidates) >= 2:
        non_soma = [c for c in candidates if c != soma]
        if len(non_soma) == 1:
            return non_soma[0]
        return choose_neighbor_by_boundary(info, by_id, non_soma)
    best = candidates[0]
    best_sdf = np.inf
    best_faces = 0
    for c in candidates:
        nb = by_id.get(c)
        if nb is None:
            continue
        if nb.median_sdf < best_sdf or (nb.median_sdf == best_sdf and nb.face_count > best_faces):
            best, best_sdf, best_faces = c, nb.median_sdf, nb.face_count
    return best


def evaluate_merge(info, by_id, opts: MergeOptions, soma: int, threshold: float):
    if not info.neighbors:
        return None
    if is_spine_leaf(info, threshold, opts.min_spine_faces):
        return None
    if info.face_count < opts.min_faces:
        return info.id, choose_neighbor_by_boundary(info, by_id, list(info.neighbors))
    if is_bridge(info, by_id, opts.bridge_max_faces, soma):
        return info.id, choose_bridge_target(info, by_id, soma)
    if info.degree == 1 and info.median_sdf >= threshold and info.face_count < opts.bridge_max_faces:
        return info.id, next(iter(info.neighbors))
    return None


def merge_segments(
    segments: np.ndarray,
    sdf: np.ndarray,
    twin: np.ndarray,
    opts: MergeOptions,
    face_areas: np.ndarray | None = None,
) -> MergeResult:
    """Port of ``merge_segments`` in segment_merge.hpp."""
    segments = np.asarray(segments, dtype=np.int64)
    n_labels = int(segments.max()) + 1
    before = int(len(np.unique(segments)))
    uf = UnionFind(n_labels)
    soma = opts.soma_id if opts.soma_id is not None else 0
    threshold = 0.0
    merges: list[MergeRecord] = []
    for _ in range(opts.max_passes):
        current = uf.roots()[segments]
        stats = build_segment_stats(current, sdf, twin, face_areas)
        if not stats:
            break
        by_id = {s.id: s for s in stats}
        soma = uf.find(opts.soma_id) if opts.soma_id is not None else detect_soma(stats, opts.soma_rule)
        threshold = compute_percentile([s.median_sdf for s in stats], opts.spine_sdf_percentile)
        changed = False
        for info in sorted(stats, key=lambda s: s.face_count):
            decision = evaluate_merge(info, by_id, opts, soma, threshold)
            if decision is None:
                continue
            src, tgt = decision
            rs, rt = uf.find(src), uf.find(tgt)
            if rs == rt:
                continue
            if info.face_count < opts.min_faces:
                rule = "artifact"
            elif is_bridge(info, by_id, opts.bridge_max_faces, soma):
                rule = "bridge"
            else:
                rule = "leaf_stub"
            uf.unite(rt, rs)
            merges.append(MergeRecord(int(src), int(tgt), rule))
            changed = True
        if not changed:
            break
    # Compact ids in order of first appearance in face order, as the C++ does.
    roots = uf.roots()[segments]
    _, first = np.unique(roots, return_index=True)
    in_order = roots[np.sort(first)]
    lut = np.full(n_labels, -1, dtype=np.int64)
    lut[in_order] = np.arange(len(in_order))
    return MergeResult(
        labels=lut[roots],
        segments_before=before,
        segments_after=len(in_order),
        soma_segment=int(lut[uf.find(soma)]),
        spine_sdf_threshold=float(threshold),
        merges=merges,
    )


# --------------------------------------------------------------------------- regularize


@dataclass
class RegularizeReport:
    faces_moved: int = 0
    pinches_fixed: int = 0
    triple_fixes: int = 0
    merges: list[tuple[int, int, str]] = field(default_factory=list)
    iterations: int = 0


def _compact(labels: np.ndarray, keep_first: int | None = None) -> tuple[np.ndarray, int | None]:
    uniq, inv = np.unique(labels, return_inverse=True)
    new_keep = None
    if keep_first is not None:
        new_keep = int(np.searchsorted(uniq, keep_first))
    return inv.reshape(-1), new_keep


class _Regularizer:
    def __init__(self, faces, twin, labels, soma_part, min_faces, report):
        self.faces = np.asarray(faces, dtype=np.int64)
        self.twin = twin
        self.src, self.tgt = halfedges(self.faces)
        self.n_vertices = int(self.faces.max()) + 1
        self.vf = vertex_face_incidence(self.faces, self.n_vertices).tocsr()
        self.labels = labels.copy()
        self.soma = soma_part
        self.min_faces = min_faces
        self.report = report

    # -- helpers ----------------------------------------------------------------

    def sizes(self):
        return np.bincount(self.labels, minlength=int(self.labels.max()) + 1)

    def merge(self, source: int, target: int, rule: str):
        if source == self.soma:
            source, target = target, source
        self.labels[self.labels == source] = target
        self.report.merges.append((int(source), int(target), rule))

    def split_components(self):
        """Give every connected piece its own label; absorb tiny pieces."""
        n, comp = label_components(self.twin, self.labels)
        soma_faces = self.labels == self.soma
        # The soma keeps its largest piece.
        soma_comp = np.bincount(comp[soma_faces]).argmax()
        self.labels = comp
        self.soma = int(soma_comp)
        while True:
            sizes = self.sizes()
            small = [i for i in np.flatnonzero((sizes > 0) & (sizes < self.min_faces)) if i != self.soma]
            if not small:
                break
            pairs, counts = _boundary_pairs(self.labels, self.twin)
            best: dict[int, tuple[int, int]] = {}
            for (a, b), c in zip(pairs.tolist(), counts.tolist()):
                for x, y in ((a, b), (b, a)):
                    if c > best.get(x, (-1, 0))[1]:
                        best[x] = (y, c)
            done = set()
            for s in sorted(small, key=lambda i: sizes[i]):
                if s in done or s not in best:
                    continue
                t = best[s][0]
                if t in done:
                    continue
                self.merge(s, t, "fragment")
                done.update((s, t))
            if not done:
                break
        self.labels, self.soma = _compact(self.labels, self.soma)

    def boundary_halfedges(self):
        h = np.flatnonzero(self.labels[np.arange(len(self.twin)) // 3] != self.labels[self.twin // 3])
        return h

    # -- problem fixes ----------------------------------------------------------

    def smooth_boundaries(self, max_rounds: int = 100) -> None:
        """Flip 'teeth': faces with two or three edges on the boundary to one neighbour.

        Zig-zag boundaries leave such faces; their remaining edge would be a
        chord of the cut loop that a cap triangulation could reuse.  Every flip
        shortens the boundary, so this terminates.
        """
        sizes = self.sizes()
        for _ in range(max_rounds):
            nb = self.labels[self.twin // 3].reshape(-1, 3)
            own = self.labels[:, None]
            diff = nb != own
            k = diff.sum(1)
            cand = np.flatnonzero(k >= 2)
            if len(cand) == 0:
                return
            d = diff[cand]
            n = nb[cand]
            # target: the neighbour label on the face's boundary edges, if unique
            first = n[np.arange(len(cand)), np.argmax(d, axis=1)]
            same = np.where(d, n == first[:, None], True).all(1)
            cand, first = cand[same], first[same]
            # flip an independent set (no two candidates sharing an edge)
            taken = np.zeros(len(self.labels), dtype=bool)
            flip = []
            for f, t in zip(cand.tolist(), first.tolist()):
                nbf = self.twin[3 * f : 3 * f + 3] // 3
                if taken[nbf].any() or sizes[self.labels[f]] <= 1:
                    continue
                taken[f] = True
                flip.append((f, t))
            for f, t in flip:
                sizes[self.labels[f]] -= 1
                sizes[t] += 1
                self.labels[f] = t
            self.report.faces_moved += len(flip)

    def fix_pinches(self) -> bool:
        b = self.boundary_halfedges()
        own = self.labels[b // 3]
        key = own * self.n_vertices + self.src[b]
        u, c = np.unique(key, return_counts=True)
        pinch_vertices = np.unique(u[c > 1] % self.n_vertices)
        if len(pinch_vertices) == 0:
            return False
        sizes = self.sizes()
        moved = 0
        for v in pinch_vertices.tolist():
            fan = self.vf.indices[self.vf.indptr[v] : self.vf.indptr[v + 1]]
            labs = self.labels[fan]
            vals, cnt = np.unique(labs, return_counts=True)
            # Majority label in the fan; ties go to the bigger part.
            order = np.lexsort((sizes[vals], cnt))
            target = vals[order[-1]]
            change = fan[labs != target]
            self.labels[change] = target
            moved += len(change)
        self.report.pinches_fixed += len(pinch_vertices)
        self.report.faces_moved += moved
        return True

    def loops_by_part(self):
        """Loops per part: list of (part, Loop, neighbour labels per halfedge)."""
        b = self.boundary_halfedges()
        own = self.labels[b // 3]
        order = np.argsort(own, kind="stable")
        b, own = b[order], own[order]
        splits = np.flatnonzero(np.diff(own)) + 1
        out = []
        for chunk in np.split(b, splits):
            if len(chunk) == 0:
                continue
            part = int(self.labels[chunk[0] // 3])
            for loop in trace_loops(chunk, self.src, self.tgt):
                nb = self.labels[self.twin[loop.halfedges] // 3]
                out.append((part, loop, nb))
        return out

    def fix_triples(self, loops) -> bool:
        sizes = self.sizes()
        problems = []
        for part, loop, nb in loops:
            vals = np.unique(nb)
            if len(vals) > 1:
                problems.append((sizes[part], part, loop, nb))
        if not problems:
            return False
        touched: set[int] = set()
        for _, part, loop, nb in sorted(problems, key=lambda p: p[0]):
            vals, cnt = np.unique(nb, return_counts=True)
            involved = {part, *vals.tolist()}
            if involved & touched:
                continue
            touched |= involved
            dominant = int(vals[np.argmax(cnt)])
            for minor in vals.tolist():
                if minor == dominant:
                    continue
                he = loop.halfedges[nb == minor]
                verts = np.unique(np.concatenate([self.src[he], self.tgt[he]]))
                faces = np.unique(self.vf[verts].indices)
                faces = faces[self.labels[faces] == minor]
                self.labels[faces] = dominant
                self.report.faces_moved += len(faces)
            self.report.triple_fixes += 1
        return True

    def fix_multi_loops(self, loops) -> bool:
        seen: dict[tuple[int, int], int] = defaultdict(int)
        for part, _, nb in loops:
            seen[(part, int(nb[0]))] += 1
        bad = [(a, b) for (a, b), c in seen.items() if c > 1]
        if not bad:
            return False
        sizes = self.sizes()
        touched: set[int] = set()
        for a, b in sorted(bad, key=lambda p: min(sizes[p[0]], sizes[p[1]])):
            if a in touched or b in touched:
                continue
            small, big = (a, b) if sizes[a] <= sizes[b] else (b, a)
            self.merge(small, big, "multi_loop")
            touched.update((a, b))
        return True

    def fix_cycles(self) -> bool:
        pairs, counts = _boundary_pairs(self.labels, self.twin)
        n = int(self.labels.max()) + 1
        if len(pairs) == n - 1:
            return False  # connected with n-1 edges: a tree
        adj = defaultdict(list)
        for (a, b) in pairs.tolist():
            adj[a].append(b)
            adj[b].append(a)
        parent = {self.soma: -1}
        dq = deque([self.soma])
        extra = None
        while dq and extra is None:
            x = dq.popleft()
            for y in adj[x]:
                if y not in parent:
                    parent[y] = x
                    dq.append(y)
                elif parent[x] != y:
                    extra = (x, y)
                    break
        if extra is None:
            return False
        sizes = self.sizes()
        a, b = extra
        small, big = (a, b) if sizes[a] <= sizes[b] else (b, a)
        self.merge(small, big, "cycle")
        return True

    def run(self, max_iter: int = 100):
        for it in range(max_iter):
            self.report.iterations = it + 1
            self.split_components()
            self.smooth_boundaries()
            self.split_components()
            if self.fix_pinches():
                continue
            try:
                loops = self.loops_by_part()
            except NonSimpleLoopError:
                continue
            if self.fix_triples(loops):
                continue
            if self.fix_multi_loops(loops):
                continue
            if self.fix_cycles():
                continue
            return self.labels, self.soma
        raise RuntimeError("could not regularize part boundaries; try a larger lambda or min_faces")


def regularize_parts(faces, twin, labels, soma_part: int, min_faces: int = DEFAULT_MIN_FACES):
    """Make every part boundary a set of simple loops, each shared by exactly
    two parts, with the part graph a tree.  Returns (labels, soma, report)."""
    report = RegularizeReport()
    r = _Regularizer(faces, twin, np.asarray(labels, dtype=np.int64), soma_part, min_faces, report)
    out, soma = r.run()
    return out, soma, report


# --------------------------------------------------------------------------- labelling

SOMA, DENDRITE, SPINE = "soma", "dendrite", "spine"


@dataclass
class PartTree:
    labels: np.ndarray  # part id per face; 0 is the soma, parents before children
    kinds: list[str]
    parent: list[int]  # parent part id, -1 for the soma
    median_sdf: np.ndarray
    face_count: np.ndarray
    spine_sdf_threshold: float


def build_part_tree(
    labels: np.ndarray,
    soma_part: int,
    sdf: np.ndarray,
    twin: np.ndarray,
    spine_sdf_percentile: float = DEFAULT_SPINE_SDF_PERCENTILE,
    min_spine_faces: int = DEFAULT_MIN_SPINE_FACES,
    spine_max_faces: int | None = None,
) -> PartTree:
    """Renumber parts breadth-first from the soma and label them.

    A part is a spine if it is an end part (one neighbour), thinner than the
    ``spine_sdf_percentile`` of part median SDFs, has at least
    ``min_spine_faces`` faces and (if given) at most ``spine_max_faces``.
    """
    n = int(labels.max()) + 1
    pairs, _ = _boundary_pairs(labels, twin)
    adj = defaultdict(list)
    for a, b in pairs.tolist():
        adj[a].append(b)
        adj[b].append(a)
    order = [soma_part]
    parent_old = {soma_part: -1}
    dq = deque([soma_part])
    while dq:
        x = dq.popleft()
        for y in sorted(adj[x]):
            if y not in parent_old:
                parent_old[y] = x
                order.append(y)
                dq.append(y)
    if len(order) != n:
        raise RuntimeError("part graph is not connected")
    new_id = np.empty(n, dtype=np.int64)
    new_id[np.asarray(order)] = np.arange(n)
    new_labels = new_id[labels]
    parent = [-1] + [int(new_id[parent_old[o]]) for o in order[1:]]
    counts = np.bincount(new_labels, minlength=n)
    med = _medians(new_labels, sdf, n)
    threshold = compute_percentile(med.tolist(), spine_sdf_percentile)
    degree = np.zeros(n, dtype=np.int64)
    for p in parent[1:]:
        degree[p] += 1
    degree[1:] += 1
    kinds = []
    for i in range(n):
        if i == 0:
            kinds.append(SOMA)
        elif (
            degree[i] == 1
            and med[i] < threshold
            and counts[i] >= min_spine_faces
            and (spine_max_faces is None or counts[i] <= spine_max_faces)
        ):
            kinds.append(SPINE)
        else:
            kinds.append(DENDRITE)
    return PartTree(new_labels, kinds, parent, med, counts, threshold)
