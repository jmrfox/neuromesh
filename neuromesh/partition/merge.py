"""Anatomy-aware segment merging and part labelling.

``merge_segments`` is a close port of neuromesh-cgal's ``segment_merge.hpp``:
union-find passes that absorb tiny islands (``artifact``), neck/bridge slivers
(``bridge``) and thick leaf stubs (``leaf_stub``), while thin end segments are
kept as spines.

``build_part_graph`` is new.  Closed parts with one shared cap per cut need
every boundary between parts to be one simple loop separating exactly two
parts, and the parts to form a tree.  It removes pinches and triple junctions
by moving a few faces, and merges parts only where that is not enough.

``label_parts`` names each final part soma, dendrite or spine.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field

import numpy as np

from .polygon import triangulate_loop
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
DEFAULT_SPINE_MAX_AREA_FRACTION = 0.025  # a spine has at most 2.5% of the cell's surface
# A spine is at most this long (extent along its principal axis) in soma radii,
# the soma radius being sqrt(soma surface area / 4 pi).  Longer thin parts are
# processes, so dendrite (README / D-10).
DEFAULT_SPINE_MAX_LENGTH_SOMA_RADII = 1.5
# D-16: a spine (after its chunks are merged) smaller than this fraction of the cell's surface
# joins the soma or dendrite it attaches to.  0 turns it off.
DEFAULT_SPINE_MIN_AREA_FRACTION = 0.0002
LABEL_RULES = ("structure", "sdf")


@dataclass
class MergeOptions:
    min_faces: int = DEFAULT_MIN_FACES
    min_spine_faces: int = DEFAULT_MIN_SPINE_FACES
    bridge_max_faces: int = DEFAULT_BRIDGE_MAX_FACES
    spine_sdf_percentile: float = DEFAULT_SPINE_SDF_PERCENTILE
    soma_id: int | None = None
    max_passes: int = DEFAULT_MAX_PASSES
    soma_rule: str = "faces"  # "faces" (C++) or "thick_area"
    leaf_stub_into_soma: bool = True  # C++ behaviour; the pipeline default is False (D-10)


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
        target = next(iter(info.neighbors))
        if target == soma and not opts.leaf_stub_into_soma:
            return None  # a small thick leaf on the soma may be a stubby spine: keep it
        return info.id, target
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


def _compact(labels: np.ndarray, keep_first: int | None = None) -> tuple[np.ndarray, int | None]:
    uniq, inv = np.unique(labels, return_inverse=True)
    new_keep = None
    if keep_first is not None:
        new_keep = int(np.searchsorted(uniq, keep_first))
    return inv.reshape(-1), new_keep


class _Regularizer:
    def __init__(self, faces, twin, labels, soma_part, min_faces, report, *, sdf, face_areas, rule,
                 vertices=None, merge_dents=True):
        self.faces = np.asarray(faces, dtype=np.int64)
        self.twin = twin
        self.src, self.tgt = halfedges(self.faces)
        self.n_vertices = int(self.faces.max()) + 1
        self.vf = vertex_face_incidence(self.faces, self.n_vertices).tocsr()
        self.labels = labels.copy()
        self.soma = soma_part
        self.min_faces = min_faces
        self.report = report
        self.sdf = np.asarray(sdf, dtype=np.float64)
        self.face_areas = np.asarray(face_areas, dtype=np.float64)
        self.rule = rule
        self.forced_dendrite = np.zeros(len(self.labels), dtype=bool)
        self.forced_spine = np.zeros(len(self.labels), dtype=bool)
        self.vertices = None if vertices is None else np.asarray(vertices, dtype=np.float64)
        self.merge_dents = merge_dents and vertices is not None
        self.spine_threshold = 0.0
        self._reported: set = set()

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

    # -- kinds and handles (D-9) ---------------------------------------------

    def kinds(self) -> list[str]:
        """Provisional soma / dendrite / spine kind of every current part."""
        n = int(self.labels.max()) + 1
        med = _medians(self.labels, self.sdf, n)
        cnt = np.bincount(self.labels, minlength=n)
        area = np.bincount(self.labels, weights=self.face_areas, minlength=n)
        forced = np.bincount(self.labels, weights=self.forced_dendrite.astype(float), minlength=n) > 0.5 * cnt
        spine_forced = np.bincount(self.labels, weights=self.forced_spine.astype(float), minlength=n) > 0.5 * cnt
        rule = self.rule
        thr = compute_percentile(med.tolist(), rule.spine_sdf_percentile)
        total = float(self.face_areas.sum())
        max_len = None
        limit = rule.spine_max_length_soma_radii
        if limit is not None and limit > 0 and self.vertices is not None:  # <= 0 or None: no limit
            max_len = limit * float(np.sqrt(area[self.soma] / (4 * np.pi)))
        if rule.label_rule == "structure":
            self.spine_threshold = thr  # logged only: the structure rule does not use thickness
            return self._kinds_structure(area, forced, spine_forced, total, max_len)
        if rule.label_rule != "sdf":
            raise ValueError(f"label_rule must be one of {LABEL_RULES}, got {rule.label_rule!r}")
        too_long = 0
        out = []
        for i in range(n):
            if i == self.soma:
                out.append(SOMA)
            elif spine_forced[i] and not forced[i]:
                out.append(SPINE)  # small part on a handle: tunnels only occur in spines
            elif (
                not forced[i]
                and cnt[i] >= rule.min_spine_faces
                and med[i] < thr
                and area[i] <= rule.spine_max_area_fraction * total
                and (rule.spine_max_faces is None or cnt[i] <= rule.spine_max_faces)
            ):
                if max_len is not None and self._length(i) > max_len:
                    too_long += 1
                    out.append(DENDRITE)
                else:
                    out.append(SPINE)
            else:
                out.append(DENDRITE)
        self.report.too_long_for_spine = too_long
        self.report.spine_max_length = max_len
        self.spine_threshold = thr
        return out

    def _kinds_structure(self, area, forced, spine_forced, total, max_len) -> list[str]:
        """D-15 label rule.  Dendrites are processes: a part too big or too long to be a
        spine (more than ``spine_max_area_fraction`` of the surface, or longer than the
        spine length limit), and every part on the path from the soma to one.  Each
        remaining connected group of parts is one protrusion off the soma or a dendrite:
        a spine, unless the group as a whole is too big or long, then dendrite.  Spine
        groups are merged into one part by ``merge_spine_pieces``, so a spine only
        touches the soma or dendrites.  Thickness is not used: next to the soma a spine
        base reads as thick as the soma (see README)."""
        n = len(area)
        lim_area = self.rule.spine_max_area_fraction * total
        spine_only = spine_forced & ~forced
        too_long = 0

        def too_big(ids) -> bool:
            nonlocal too_long
            if float(area[ids].sum()) > lim_area:
                return True
            if max_len is not None and self._extent(ids) > max_len:
                too_long += 1
                return True
            return False

        _, _, adj = self._adjacency()
        out = [SPINE] * n
        out[self.soma] = SOMA
        process = [i for i in range(n) if i != self.soma and not spine_only[i]
                   and (forced[i] or too_big([i]))]
        parent = {self.soma: -1}
        dq = deque([self.soma])
        while dq:
            x = dq.popleft()
            for y in sorted(adj[x]):
                if y not in parent and not spine_only[y]:
                    parent[y] = x
                    dq.append(y)
        for p in process:
            x = p
            while x not in (-1, self.soma) and out[x] != DENDRITE:
                out[x] = DENDRITE
                x = parent.get(x, -1)  # unreachable (only through forced spines): fix_orphans
        seen: set[int] = set()
        for i in range(n):
            if out[i] != SPINE or i in seen:
                continue
            comp, st = [], [i]
            seen.add(i)
            while st:
                x = st.pop()
                comp.append(x)
                for y in adj[x]:
                    if y not in seen and out[y] == SPINE:
                        seen.add(y)
                        st.append(y)
            if len(comp) > 1 and too_big(comp):
                for x in comp:
                    if not spine_only[x]:
                        out[x] = DENDRITE
        self.report.too_long_for_spine = too_long
        self.report.spine_max_length = max_len
        return out

    def _extent(self, ids) -> float:
        """Extent along the principal axis of the union of parts ``ids``."""
        ids = [int(i) for i in ids]
        if len(ids) == 1:
            return self._length(ids[0])
        faces = np.flatnonzero(np.isin(self.labels, ids))
        v = self.vertices[np.unique(self.faces[faces])]
        if len(v) < 3:
            return 0.0
        v = v - v.mean(axis=0)
        axis = np.linalg.eigh(np.cov(v.T))[1][:, -1]
        return float(np.ptp(v @ axis))

    def _length(self, i: int) -> float:
        """Extent of part i along its principal axis (cached per face set)."""
        faces = np.flatnonzero(self.labels == i)
        key = (i, len(faces), int(faces[0]) if len(faces) else -1, int(faces[-1]) if len(faces) else -1)
        cache = self.__dict__.setdefault("_length_cache", {})
        if key not in cache:
            v = self.vertices[np.unique(self.faces[faces])]
            v = v - v.mean(axis=0)
            if len(v) < 3:
                cache[key] = 0.0
            else:
                axis = np.linalg.eigh(np.cov(v.T))[1][:, -1]
                cache[key] = float(np.ptp(v @ axis))
        return cache[key]

    def _adjacency(self):
        pairs, counts = _boundary_pairs(self.labels, self.twin)
        adj = defaultdict(set)
        for a, b in pairs.tolist():
            adj[a].add(b)
            adj[b].add(a)
        return pairs, counts, adj

    def _case(self, kind: str, a: int, b: int):
        """Record a handle/cycle case by the vertices on the a/b boundary (ids stay valid)."""
        h = np.arange(len(self.twin))
        own, oth = self.labels[h // 3], self.labels[self.twin // 3]
        verts = np.unique(self.src[(own == a) & (oth == b)])
        self.report.cases.append({"kind": kind, "vertices": verts})

    def _small(self, i: int) -> bool:
        """Small enough to be a spine (area cap), and not forced to dendrite."""
        sel = self.labels == i
        if self.forced_dendrite[sel].mean() > 0.5:
            return False
        return float(self.face_areas[sel].sum()) <= self.rule.spine_max_area_fraction * float(self.face_areas.sum())

    def _force_spine(self, i: int, other: int, kind: str):
        self._case(kind, i, other)
        self.forced_spine[self.labels == i] = True
        self.report.dendrites_relabelled_spine += 1

    def merge_spine_pieces(self, kinds) -> bool:
        """D-9.5: adjacent spine-labelled parts are pieces of one spine: merge them."""
        pairs, _, _ = self._adjacency()
        sizes = self.sizes()
        touched: set[int] = set()
        did = False
        for a, b in pairs.tolist():
            if kinds[a] == SPINE and kinds[b] == SPINE and a not in touched and b not in touched:
                small, big = (a, b) if sizes[a] <= sizes[b] else (b, a)
                self._case("spine_chunks_merged", small, big)
                self.merge(small, big, "spine_pieces")
                touched.update((a, b))
                did = True
        return did

    def fix_orphans(self, kinds) -> bool:
        """A soma/dendrite part reachable only through spine parts means those
        'spines' are really thin dendrite pieces: relabel them dendrite."""
        _, _, adj = self._adjacency()
        n = len(kinds)
        reach = {self.soma}
        dq = deque([self.soma])
        while dq:
            x = dq.popleft()
            for y in adj[x]:
                if y not in reach and kinds[y] != SPINE:
                    reach.add(y)
                    dq.append(y)
        orphans = [i for i in range(n) if kinds[i] != SPINE and i not in reach]
        if not orphans:
            return False
        bridge = {y for o in orphans for y in adj[o] if kinds[y] == SPINE}
        for b in bridge:
            self.forced_dendrite[self.labels == b] = True
        self.report.spines_relabelled_dendrite += len(bridge)
        return bool(bridge)

    def fix_dendrite_handles(self, loops, kinds) -> bool:
        """D-9.4: two non-spine parts sharing 2+ loops.  Dendrite-dendrite pairs are
        merged; a pair involving the soma is never merged (it stays a contact).

        Tunnels occur only in spines: if one of the two parts is small enough to be
        a spine (a thick head or stubby spine the thinness rule called dendrite),
        it is relabelled spine instead, and the handle becomes attachment + contact."""
        seen: dict[tuple[int, int], list] = defaultdict(list)
        for part, loop, nb in loops:
            other = int(nb[0])
            if part < other:
                seen[(part, other)].append(loop)
        sizes = self.sizes()
        did = False
        touched: set[int] = set()
        for (a, b), ls in seen.items():
            if len(ls) < 2 or SPINE in (kinds[a], kinds[b]) or a in touched or b in touched:
                continue  # (touched: merged earlier in this pass, so ``loops`` is stale for it)
            small_parts = [x for x in (a, b) if kinds[x] == DENDRITE and self._small(x)]
            if small_parts:
                if did:
                    continue  # relabel on the next, fresh pass
                x = min(small_parts, key=lambda q: sizes[q])
                self._force_spine(x, b if x == a else a, "handle_small_part_relabelled_spine")
                return True
            key = ("handle", min(a, b), max(a, b))
            if SOMA in (kinds[a], kinds[b]):
                if key not in self._reported:
                    self._reported.add(key)
                    self._case("handle_soma_dendrite_kept_as_contact", a, b)
                continue
            self._case("handle_dendrite_dendrite_merged", a, b)
            small, big = (a, b) if sizes[a] <= sizes[b] else (b, a)
            self.merge(small, big, "dendrite_handle")
            touched.update((a, b))
            did = True
        return did

    def fix_dendrite_cycles(self, kinds) -> bool:
        """D-9.4: a cycle through soma/dendrite parts only: merge one dendrite-dendrite
        pair on it (a cycle of 3+ parts always has an edge away from the soma)."""
        _, _, adj = self._adjacency()
        ns = [i for i in range(len(kinds)) if kinds[i] != SPINE]
        nsset = set(ns)
        parent = {self.soma: -1}
        depth = {self.soma: 0}
        dq = deque([self.soma])
        extra = None
        while dq and extra is None:
            x = dq.popleft()
            for y in sorted(adj[x]):
                if y not in nsset:
                    continue
                if y not in parent:
                    parent[y], depth[y] = x, depth[x] + 1
                    dq.append(y)
                elif parent[x] != y and parent.get(y) != x:
                    extra = (x, y)
                    break
        if extra is None:
            return False
        # cycle = path x -> lca -> y plus edge (x, y)
        x, y = extra
        px, py = [x], [y]
        while px[-1] != py[-1]:
            if depth[px[-1]] >= depth[py[-1]]:
                px.append(parent[px[-1]])
            else:
                py.append(parent[py[-1]])
        cycle = px + py[-2::-1]
        edges = list(zip(cycle, cycle[1:] + cycle[:1]))
        sizes = self.sizes()
        small_parts = [x for x in cycle if kinds[x] == DENDRITE and self._small(x)]
        if small_parts:
            x = min(small_parts, key=lambda q: sizes[q])
            i = cycle.index(x)
            self._force_spine(x, cycle[i - 1], "cycle_small_part_relabelled_spine")
            return True
        dd = [(a, b) for a, b in edges if kinds[a] == DENDRITE and kinds[b] == DENDRITE]
        if not dd:
            raise RuntimeError(f"cycle through parts {cycle} has no dendrite-dendrite edge to merge")
        a, b = min(dd, key=lambda e: min(sizes[e[0]], sizes[e[1]]))
        self._case("cycle_through_soma_dendrite_merged", a, b)
        small, big = (a, b) if sizes[a] <= sizes[b] else (b, a)
        self.merge(small, big, "dendrite_cycle")
        return True

    def merge_small_spines(self, loops, kinds) -> bool:
        """D-16: a spine smaller than ``spine_min_area_fraction`` of the surface joins the
        soma or dendrite it attaches to (through its smallest loop, its neck)."""
        frac = self.rule.spine_min_area_fraction
        if not frac or frac <= 0:
            return False
        area = np.bincount(self.labels, weights=self.face_areas, minlength=len(kinds))
        limit = frac * float(self.face_areas.sum())
        best: dict[int, tuple[float, int]] = {}
        for part, loop, nb in loops:
            if kinds[part] != SPINE or area[part] >= limit or self.vertices is None:
                continue
            a = _loop_area(self.vertices, loop.vertices)
            if part not in best or a < best[part][0]:
                best[part] = (a, int(nb[0]))
        did = False
        for part, (_, target) in sorted(best.items()):
            if kinds[target] == SPINE:
                continue  # (cannot happen after merge_spine_pieces)
            self._case("spine_below_min_area", part, target)
            self.merge(part, target, "spine_below_min_area")
            did = True
        return did

    def fix_dents(self, loops) -> bool:
        """A leaf part (one boundary loop) whose closed volume is not positive is a
        flat or concave patch, not a protrusion: it cannot be a compartment, so it
        joins its only neighbour (the soma included).  The volume is measured with
        the cap the output would use (earcut, and the fan fallback): a dent by
        either counts."""
        if not self.merge_dents:
            return False
        per_part = defaultdict(list)
        for part, loop, nb in loops:
            per_part[part].append((loop, int(nb[0])))
        V, F = self.vertices, self.faces
        did = False
        touched: set[int] = set()
        for part, ls in per_part.items():
            if len(ls) != 1 or part == self.soma:
                continue
            loop, nb = ls[0]
            if part in touched or nb in touched:
                continue
            pts = V[loop.vertices]
            c = pts.mean(axis=0)
            surf = _tet_volume(V[F[self.labels == part]] - c)
            vols = []
            # make_cap triangulates the loop in the neighbour's (parent's) direction;
            # earcut on a far-from-planar loop gives different caps per direction,
            # so try both directions and the fan fallback.
            for reverse in (True, False):
                lp = pts[::-1] if reverse else pts
                for fan in (False, True):
                    tri = triangulate_loop(lp, force_fan=fan)
                    cap_pts = lp if tri.center is None else np.vstack([lp, tri.center[None, :]])
                    tris = cap_pts[tri.triangles]
                    # this part's cap runs against its own boundary direction
                    vols.append(surf + _tet_volume((tris if reverse else tris[:, ::-1]) - c))
            if min(vols) > 0:
                continue
            self._case("dent_merged", part, nb)
            self.merge(part, nb, "dent")
            touched.update((part, nb))
            did = True
        return did

    def run(self, max_iter: int = 200):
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
            if self.fix_dents(loops):
                continue
            kinds = self.kinds()
            if self.merge_spine_pieces(kinds):
                continue
            if self.fix_orphans(kinds):
                continue
            if self.fix_dendrite_handles(loops, kinds):
                continue
            if self.fix_dendrite_cycles(kinds):
                continue
            if self.merge_small_spines(loops, kinds):
                continue
            return self.labels, self.soma, kinds, loops
        raise RuntimeError("could not regularize part boundaries; try a larger lambda or min_faces")


def _tet_volume(tris: np.ndarray) -> float:
    """Signed volume of the triangles' cones from the origin."""
    return float(np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2])).sum() / 6.0)


@dataclass
class KindRule:
    """When a part is a spine: thin, small, not tiny (D-10)."""

    spine_sdf_percentile: float = DEFAULT_SPINE_SDF_PERCENTILE
    min_spine_faces: int = DEFAULT_MIN_SPINE_FACES
    spine_max_area_fraction: float = DEFAULT_SPINE_MAX_AREA_FRACTION
    spine_max_faces: int | None = None
    spine_max_length_soma_radii: float | None = DEFAULT_SPINE_MAX_LENGTH_SOMA_RADII
    spine_min_area_fraction: float = DEFAULT_SPINE_MIN_AREA_FRACTION  # D-16; 0 = off
    label_rule: str = "structure"  # D-15 rule, or "sdf": the thinness percentile rule of PR #1


@dataclass
class RegularizeReport:
    faces_moved: int = 0
    pinches_fixed: int = 0
    triple_fixes: int = 0
    spines_relabelled_dendrite: int = 0
    dendrites_relabelled_spine: int = 0
    too_long_for_spine: int = 0  # thin, small parts labelled dendrite by the length limit
    spine_max_length: float | None = None  # the limit, in mesh units
    merges: list[tuple[int, int, str]] = field(default_factory=list)
    cases: list[dict] = field(default_factory=list)
    iterations: int = 0


# --------------------------------------------------------------------------- part graph

SOMA, DENDRITE, SPINE = "soma", "dendrite", "spine"
ATTACHMENT, CONTACT = "attachment", "contact"


@dataclass
class JunctionSpec:
    """A loop shared by two parts, before cutting.  ``parent`` is nearer the soma."""

    parent: int
    child: int
    kind: str  # "attachment" (tree edge) or "contact" (extra loop, from a handle)
    vertices: np.ndarray  # loop vertex ids (parent's direction)


@dataclass
class PartGraph:
    labels: np.ndarray  # part id per face; 0 is the soma, parents numbered before children
    kinds: list[str]
    parent: list[int]  # attachment-tree parent, -1 for the soma
    junctions: list[JunctionSpec]  # attachments first (by child id), then contacts
    median_sdf: np.ndarray
    face_count: np.ndarray
    spine_sdf_threshold: float
    report: RegularizeReport
    attachment_rule: str = "spine neck = shared loop with the smallest cap area (tie: lowest median SDF of the spine faces on the loop)"


def _loop_area(vertices: np.ndarray, loop_vertices: np.ndarray) -> float:
    from .polygon import newell_normal

    return float(np.linalg.norm(newell_normal(vertices[loop_vertices])))


def build_part_graph(
    vertices: np.ndarray,
    faces: np.ndarray,
    twin: np.ndarray,
    labels: np.ndarray,
    soma_part: int,
    sdf: np.ndarray,
    face_areas: np.ndarray,
    rule: KindRule | None = None,
    min_faces: int = DEFAULT_MIN_FACES,
    merge_dents: bool = True,
) -> PartGraph:
    """Regularize part boundaries, label parts and choose attachment/contact junctions (D-9).

    - Every shared boundary is a set of simple loops between exactly two parts.
    - Spines are never merged into the soma or a dendrite because of a handle.
      A spine sharing several loops with its neighbours keeps the loop with the
      smallest cap area as its attachment (its neck); the others are contacts.
    - Handles among soma/dendrite parts are reported; dendrite-dendrite ones are
      merged, soma ones kept as contacts.  Nothing is ever merged into the soma.
    - Attachment junctions form a tree rooted at the soma.
    """
    rule = rule or KindRule()
    report = RegularizeReport()
    r = _Regularizer(np.asarray(faces), twin, np.asarray(labels, dtype=np.int64), soma_part, min_faces, report,
                     sdf=sdf, face_areas=face_areas, rule=rule, vertices=vertices, merge_dents=merge_dents)
    lab, soma, kinds, loops = r.run()
    n = len(kinds)
    # Loops per unordered pair, with the owning part's direction.
    pair_loops: dict[tuple[int, int], list[tuple[int, np.ndarray]]] = defaultdict(list)
    for part, loop, nb in loops:
        other = int(nb[0])
        if part < other:
            pair_loops[(part, other)].append((part, loop.vertices))
    adj = defaultdict(set)
    for a, b in pair_loops:
        adj[a].add(b)
        adj[b].add(a)
    # Attachment tree over soma/dendrite parts: BFS from the soma.
    parent_old = {soma: -1}
    order = [soma]
    dq = deque([soma])
    while dq:
        x = dq.popleft()
        for y in sorted(adj[x]):
            if y not in parent_old and kinds[y] != SPINE:
                parent_old[y] = x
                order.append(y)
                dq.append(y)
    # Spines attach through their neck loop.
    med_face = sdf
    attach_loop: dict[int, tuple[int, np.ndarray]] = {}
    for i in range(n):
        if kinds[i] != SPINE:
            continue
        cands = []
        for j in adj[i]:
            for owner, lv in pair_loops[(min(i, j), max(i, j))]:
                area = _loop_area(vertices, lv)
                fs = r.vf[lv].indices
                fs = fs[lab[fs] == i]
                tie = float(np.median(med_face[fs])) if len(fs) else np.inf
                cands.append((area, tie, j, owner, lv))
        if not cands:
            raise RuntimeError(f"spine part {i} has no neighbour")
        area, _, j, owner, lv = min(cands, key=lambda c: (c[0], c[1]))
        parent_old[i] = j
        attach_loop[i] = (owner, lv)
    spines = [i for i in range(n) if kinds[i] == SPINE]
    order += sorted(spines, key=lambda i: order.index(parent_old[i]))
    if len(order) != n:
        raise RuntimeError("attachment tree does not reach every part")
    new_id = np.empty(n, dtype=np.int64)
    new_id[np.asarray(order)] = np.arange(n)
    depth = {soma: 0}
    for o in order[1:]:
        depth[o] = depth[parent_old[o]] + 1

    def oriented(owner, lv, parent_part):
        # Loop vertices run in the owner's halfedge direction; store the parent's.
        return lv if owner == parent_part else lv[::-1].copy()

    specs_att, specs_con = [], []
    for o in order[1:]:
        p = parent_old[o]
        key = (min(o, p), max(o, p))
        if o in attach_loop:
            owner, lv = attach_loop[o]
        else:
            # soma/dendrite tree edge: the largest shared loop is the attachment
            owner, lv = max(pair_loops[key], key=lambda t: _loop_area(vertices, t[1]))
        specs_att.append(JunctionSpec(int(new_id[p]), int(new_id[o]), ATTACHMENT, oriented(owner, lv, p)))
    att_sets = {(s.parent, s.child, frozenset(s.vertices.tolist())) for s in specs_att}
    for (a, b), ls in sorted(pair_loops.items()):
        pa, ch = (a, b) if (depth[a], new_id[a]) <= (depth[b], new_id[b]) else (b, a)
        for owner, lv in ls:
            v = oriented(owner, lv, pa)
            if (int(new_id[pa]), int(new_id[ch]), frozenset(v.tolist())) in att_sets:
                continue
            specs_con.append(JunctionSpec(int(new_id[pa]), int(new_id[ch]), CONTACT, v))
    specs_att.sort(key=lambda s: s.child)
    specs_con.sort(key=lambda s: (s.parent, s.child))
    new_labels = new_id[lab]
    new_kinds = [kinds[o] for o in order]
    parent = [-1] + [int(new_id[parent_old[o]]) for o in order[1:]]
    vf = r.vf
    uniq = {}
    for c in report.cases:
        uniq.setdefault((c["kind"], tuple(c["vertices"].tolist())), c)
    report.cases = list(uniq.values())
    for c in report.cases:
        fs = vf[c["vertices"]].indices if len(c["vertices"]) else np.zeros(0, int)
        c["parts"] = sorted({int(x) for x in new_labels[fs]})
        c["location"] = [float(x) for x in vertices[c["vertices"]].mean(0)] if len(c["vertices"]) else None
        del c["vertices"]
    counts = np.bincount(new_labels, minlength=n)
    med = _medians(new_labels, sdf, n)
    return PartGraph(new_labels, new_kinds, parent, specs_att + specs_con, med, counts,
                     float(r.spine_threshold), report)
