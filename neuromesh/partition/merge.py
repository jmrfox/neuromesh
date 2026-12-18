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

from .neck import DEFAULT_SPINE_NECK_RATIO, base_height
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
# D-20: field-of-view (FOV) end caps.  A spine that reaches the FOV box (within this fraction of
# the box's largest side) and whose opening onto its parent is at least FOV_CAP_MIN_OPENING of
# its own surface is a rim piece of a dendrite's flat cut end, not a protrusion: it joins its
# parent.  The opening is the area of a circle as long as the attachment loop (a loop bent
# around the cap's rim would shrink a flat-area estimate).  0.5 is a hemisphere: a part no
# deeper than a hemisphere over its opening is a lid.  Caveats: the length runs high on the
# stair-step loops of a real mesh (ratios above 1 occur), and stubby, wide spines also pass
# (about 5% of the spines on cell_wrapped_simplified_1cc.obj, none of them near its box), so
# the rule assumes no stubby spine touches the box.  Each merge logs its ratio (``opening``).
DEFAULT_FOV_MARGIN = 0.01
FOV_CAP_MIN_OPENING = 0.5
# D-30/D-33: only a flat base goes to the parent.  Its height is the median distance of its faces
# from the plane fitted to its attachment loop, in base radii (base ring / 2 pi): a flat plate scores
# about 0 however wide it is (plus the parent's own curvature under it).  The median ignores a bump
# on the plate.  Scores: TS58 0.17; a cylindrical foot of radius 2 scores 0.11, 0.31, 0.44 and 0.54
# at heights 0.3, 0.6, 0.9 and 1.2 (tests/test_neck.py), so feet from about a seventh as high as
# they are wide stay with their spine.
NECK_MAX_HEIGHT = 0.25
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


class FovBoxError(ValueError):
    """An unusable field-of-view box or margin (D-20)."""


def resolve_fov_box(vertices: np.ndarray, fov_box, margin: float) -> tuple[np.ndarray, float]:
    """(corners (2, 3), tolerance in mesh units) of a valid FOV box, else ``FovBoxError``."""
    if not np.isfinite(margin) or margin < 0:
        raise FovBoxError(f"fov_margin must be a number >= 0, got {margin}")
    if isinstance(fov_box, str):
        if fov_box != "auto":
            raise FovBoxError(f"fov_box must be None, 'auto' or (x0, y0, z0, x1, y1, z1), got {fov_box!r}")
        box = np.array([vertices.min(0), vertices.max(0)])
    else:
        box = np.asarray(fov_box, dtype=np.float64)
        if box.size != 6 or not np.isfinite(box).all():
            raise FovBoxError(f"fov_box needs 6 finite numbers x0, y0, z0, x1, y1, z1, got {fov_box!r}")
        box = box.reshape(2, 3)
        if not (box[0] < box[1]).all():
            raise FovBoxError(f"fov_box: each of x0, y0, z0 must be below x1, y1, z1, got {box.tolist()}")
    tol = margin * float(np.ptp(box, axis=0).max())
    outside = float(np.maximum(box[0] - vertices, vertices - box[1]).max())
    if outside > tol:
        raise FovBoxError(f"the mesh reaches {outside:.6g} outside fov_box {box.tolist()} (margin {tol:.6g}): "
                          f"wrong corners or units?")
    return box, tol


class _Regularizer:
    def __init__(self, faces, twin, labels, soma_part, min_faces, report, *, sdf, face_areas, rule,
                 vertices=None, merge_dents=True, seed_section=None, section_kinds=None, spine_faces=None):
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
        # D-34: faces a tunnel was moved with: their part is a spine and is never merged away as a dent
        self.tunnel_faces = (np.zeros(len(self.labels), dtype=bool) if spine_faces is None
                             else np.asarray(spine_faces, dtype=bool))
        self.forced_spine |= self.tunnel_faces
        self.vertices = None if vertices is None else np.asarray(vertices, dtype=np.float64)
        self.merge_dents = merge_dents and vertices is not None
        self.spine_threshold = 0.0
        self._reported: set = set()
        self.small_spine_faces = np.zeros(len(self.labels), dtype=bool)  # faces D-16/D-20/D-30 moved into a parent
        self.neck_done = np.zeros(len(self.labels), dtype=bool)  # D-30: faces of spines already looked at
        self.fov_box = None
        if rule.fov_box is not None and self.vertices is not None:
            self.fov_box = resolve_fov_box(self.vertices, rule.fov_box, rule.fov_margin)
        # D-21 (point guidance): seed faces carry an annotated section and never change
        # part; parts of two different sections are never merged; annotated parts take
        # their section's kind.
        self.guided = seed_section is not None
        self.seed_section = (np.full(len(self.labels), -1, dtype=np.int64) if seed_section is None
                             else np.asarray(seed_section, dtype=np.int64))
        self.locked = self.seed_section >= 0
        self.section_kinds = list(section_kinds or [])

    # -- helpers ----------------------------------------------------------------

    def sizes(self):
        return np.bincount(self.labels, minlength=int(self.labels.max()) + 1)

    def part_sections(self) -> np.ndarray:
        """Annotated section per part: -1 none, -2 two or more (never produced by merges)."""
        n = int(self.labels.max()) + 1
        out = np.full(n, -1, dtype=np.int64)
        if not self.locked.any():
            return out
        pairs = np.unique(np.stack([self.labels[self.locked], self.seed_section[self.locked]], 1), axis=0)
        for p, s in pairs.tolist():
            out[p] = s if out[p] == -1 else -2
        return out

    def may_merge(self, a: int, b: int, ps: np.ndarray | None = None) -> bool:
        """Merging parts a and b keeps at most one annotated section in the result."""
        if not self.guided:
            return True
        ps = self.part_sections() if ps is None else ps
        sa = int(ps[a]) if a < len(ps) else -1
        sb = int(ps[b]) if b < len(ps) else -1
        return sa == -1 or sb == -1 or sa == sb

    def annotated(self, i: int, ps: np.ndarray | None = None) -> bool:
        ps = self.part_sections() if ps is None else ps
        return self.guided and i < len(ps) and ps[i] != -1

    def merge(self, source: int, target: int, rule: str):
        if source == self.soma:
            source, target = target, source
        if self.guided and not self.may_merge(source, target):
            raise RuntimeError(f"internal: merge of parts {source} and {target} ({rule}) would join two "
                               "annotated sections")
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
            ps = self.part_sections()
            best: dict[int, tuple[int, int]] = {}
            for (a, b), c in zip(pairs.tolist(), counts.tolist()):
                for x, y in ((a, b), (b, a)):
                    if c > best.get(x, (-1, 0))[1] and self.may_merge(x, y, ps):
                        best[x] = (y, c)
            done = set()
            for s in sorted(small, key=lambda i: sizes[i]):
                if s in done or s not in best:
                    continue
                t = best[s][0]
                if t in done or not self.may_merge(s, t):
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
            free = ~self.locked[cand]  # seed faces (D-21) keep their part
            cand, first = cand[free], first[free]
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
            held = np.unique(labs[self.locked[fan]])  # D-21: seed faces keep their part
            if len(held) > 1:
                raise RuntimeError(
                    f"annotated points of two sections meet at one pinched vertex ({v}): "
                    "cannot separate them; check the points near "
                    f"{np.round(self.vertices[v], 1).tolist() if self.vertices is not None else v}")
            if len(held) == 1:
                target = held[0]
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
            # D-21: where point guidance put a soma/dendrite border across a spine's base,
            # moving one ring of faces only shifts the crossing; when the same junction
            # comes back, the move reaches one ring further each time.
            rings = 1
            if self.guided:
                key = (part, frozenset(vals.tolist()))
                rounds = self.__dict__.setdefault("_triple_rounds", {})
                rounds[key] = rounds.get(key, 0) + 1
                rings = rounds[key]
            for minor in vals.tolist():
                if minor == dominant:
                    continue
                he = loop.halfedges[nb == minor]
                verts = np.unique(np.concatenate([self.src[he], self.tgt[he]]))
                near = np.unique(self.vf[verts].indices)
                faces = near[self.labels[near] == minor]
                for _ in range(rings - 1):
                    grow = np.unique(self.vf[np.unique(self.faces[faces])].indices)
                    faces = grow[self.labels[grow] == minor]
                    near = np.union1d(near, grow)
                if self.locked[faces].any():
                    # D-21: seed faces keep their part.  Give the stretch to the minor
                    # neighbour instead (this part stops touching it there), if free.
                    own = near[self.labels[near] == part]
                    if not self.locked[own].any() and len(own) < (self.labels == part).sum():
                        self.labels[own] = minor
                        self.report.faces_moved += len(own)
                        continue
                    faces = faces[~self.locked[faces]]
                self.labels[faces] = dominant
                self.report.faces_moved += len(faces)
            self.report.triple_fixes += 1
        return True

    # -- kinds and handles (D-9) ---------------------------------------------

    def kinds(self) -> list[str]:
        """Provisional soma / dendrite / spine kind of every current part.  With point
        guidance (D-21) an annotated part takes its section's kind; the rules below
        label the rest, treating annotated dendrites as processes and annotated spines
        as spines."""
        if not self.guided:
            return self._kinds()
        ps = self.part_sections()
        ann = {i: self.section_kinds[s] for i, s in enumerate(ps.tolist()) if s >= 0}
        n = len(ps)
        for i, k in ann.items():
            sel = self.labels == i
            if k == SPINE:
                self.forced_spine[sel] = True
                self.forced_dendrite[sel] = False
            elif i != self.soma:
                self.forced_dendrite[sel] = True
                self.forced_spine[sel] = False
        out = self._kinds()
        for i, k in ann.items():
            if i != self.soma:
                out[i] = DENDRITE if k == SOMA else k  # a second soma piece: see pipeline log
        out[self.soma] = SOMA
        return out[:n] if len(out) > n else out

    def _kinds(self) -> list[str]:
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
        """D-15 label rule (see ``structure_kinds``) on the current parts."""
        pairs, counts = _boundary_pairs(self.labels, self.twin)
        kinds, too_long = structure_kinds(
            len(area), self.soma, area, self.rule.spine_max_area_fraction * total,
            self._extent if max_len is not None else None, max_len,
            {(int(a), int(b)): int(c) for (a, b), c in zip(pairs.tolist(), counts.tolist())},
            spine_only=spine_forced & ~forced, forced=forced,
        )
        self.report.too_long_for_spine = too_long
        self.report.spine_max_length = max_len
        return kinds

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

    def _case(self, kind: str, a: int, b: int, **extra):
        """Record a handle/cycle case by the vertices on the a/b boundary (ids stay valid)."""
        h = np.arange(len(self.twin))
        own, oth = self.labels[h // 3], self.labels[self.twin // 3]
        verts = np.unique(self.src[(own == a) & (oth == b)])
        self.report.cases.append({"kind": kind, "vertices": verts, **extra})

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
        ps = self.part_sections()
        touched: set[int] = set()
        did = False
        for a, b in pairs.tolist():
            if not self.may_merge(a, b, ps):
                continue  # D-21: two annotated spines may touch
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
        ps = self.part_sections()
        bridge = {y for o in orphans for y in adj[o] if kinds[y] == SPINE and not self.annotated(y, ps)}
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
        ps = self.part_sections()
        did = False
        touched: set[int] = set()
        for (a, b), ls in seen.items():
            if len(ls) < 2 or SPINE in (kinds[a], kinds[b]) or a in touched or b in touched:
                continue  # (touched: merged earlier in this pass, so ``loops`` is stale for it)
            small_parts = [x for x in (a, b) if kinds[x] == DENDRITE and self._small(x)
                           and not self.annotated(x, ps)]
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
            if not self.may_merge(a, b, ps):
                if key not in self._reported:
                    self._reported.add(key)
                    self._case("handle_between_sections_kept_as_contact", a, b)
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
        extras = []  # non-tree edges, in the order the BFS meets them
        while dq:
            x = dq.popleft()
            for y in sorted(adj[x]):
                if y not in nsset:
                    continue
                if y not in parent:
                    parent[y], depth[y] = x, depth[x] + 1
                    dq.append(y)
                elif parent[x] != y and parent.get(y) != x and (y, x) not in extras:
                    extras.append((x, y))
            if extras and not self.guided:
                break  # unguided: the first cycle is always fixable
        sizes = self.sizes()
        ps = self.part_sections()
        for x, y in extras:
            # cycle = path x -> lca -> y plus edge (x, y)
            px, py = [x], [y]
            while px[-1] != py[-1]:
                if depth[px[-1]] >= depth[py[-1]]:
                    px.append(parent[px[-1]])
                else:
                    py.append(parent[py[-1]])
            cycle = px + py[-2::-1]
            edges = list(zip(cycle, cycle[1:] + cycle[:1]))
            small_parts = [q for q in cycle if kinds[q] == DENDRITE and self._small(q) and not self.annotated(q, ps)]
            if small_parts:
                q = min(small_parts, key=lambda q: sizes[q])
                i = cycle.index(q)
                self._force_spine(q, cycle[i - 1], "cycle_small_part_relabelled_spine")
                return True
            dd = [(a, b) for a, b in edges if kinds[a] == DENDRITE and kinds[b] == DENDRITE
                  and self.may_merge(a, b, ps)]
            if not dd:
                if self.guided:  # D-21: a cycle through annotated sections stays; extra loops become contacts
                    key = ("cycle", tuple(sorted(cycle)))
                    if key not in self._reported:
                        self._reported.add(key)
                        self._case("cycle_between_sections_kept_as_contact", x, y)
                    continue
                raise RuntimeError(f"cycle through parts {cycle} has no dendrite-dendrite edge to merge")
            a, b = min(dd, key=lambda e: min(sizes[e[0]], sizes[e[1]]))
            self._case("cycle_through_soma_dendrite_merged", a, b)
            small, big = (a, b) if sizes[a] <= sizes[b] else (b, a)
            self.merge(small, big, "dendrite_cycle")
            return True
        return False

    def merge_small_spines(self, loops, kinds) -> bool:
        """D-16: a spine smaller than ``spine_min_area_fraction`` of the surface joins the
        soma or dendrite it attaches to (``attachment_neighbour``: the neighbour it shares
        the most boundary with).  A spine with a tunnel is kept, so the tunnel stays inside
        a spine (D-9): one with more than one boundary loop, a handle spine (``forced
        spine``) or a spine whose own surface has a handle (genus > 0).  Kept spines are
        logged once each as ``spine_below_min_area_kept`` with the reason."""
        frac = self.rule.spine_min_area_fraction
        if not frac or frac <= 0 or self.vertices is None:
            return False
        area = np.bincount(self.labels, weights=self.face_areas, minlength=len(kinds))
        limit = frac * float(self.face_areas.sum())
        ps = self.part_sections()
        per_part: dict[int, list] = defaultdict(list)
        for part, loop, nb in loops:
            if kinds[part] == SPINE and area[part] < limit and not self.annotated(part, ps):  # D-21: kept
                per_part[part].append((int(nb[0]), len(loop.halfedges), loop.vertices))
        did = False
        for part, ls in sorted(per_part.items()):
            sel = self.labels == part
            if self._keep_for_tunnel(part, sel, ls, "spine_below_min_area_kept"):
                continue
            target = attachment_neighbour([(j, n, _loop_area(self.vertices, lv)) for j, n, lv in ls])[0]
            if kinds[target] == SPINE:
                continue  # (cannot happen after merge_spine_pieces)
            self._case("spine_below_min_area", part, target)
            self.small_spine_faces[sel] = True
            self.merge(part, target, "spine_below_min_area")
            did = True
        return did

    def move_bases_to_necks(self, loops, kinds) -> bool:
        """D-30 (``neuromesh.partition.neck``): a spine whose neck ring is at most
        ``spine_neck_ratio`` of its base ring gives everything on the base side of the neck
        (a plate on its parent, with any bump on it) to its parent.  The neck is searched up to
        the spine's labelled points (D-21) or its far end; only the piece beyond the neck that
        holds them stays spine.  Not moved, logged as ``neck_kept`` with the reason: a base that
        stands up off its parent (``NECK_MAX_HEIGHT``: a foot, not a plate), a move that would add
        a tunnel to the parent's surface (D-9; a base whose tunnel the parent's count already
        includes is not caught), a base that holds faces D-34 moved out of a soma/dendrite part
        (so this rule never undoes a tunnel move), points in more than one piece beyond the neck, or a piece
        beyond the neck without the points that is big enough to be a spine of its own.  Each spine is
        looked at once; moves are logged as ``neck_moved``."""
        ratio = self.rule.spine_neck_ratio
        if not ratio or ratio <= 0 or self.vertices is None:
            return False
        from .neck import find_neck

        per_part: dict[int, list] = defaultdict(list)
        for part, loop, nb in loops:
            if kinds[part] == SPINE:
                per_part[part].append((int(nb[0]), len(loop.halfedges), loop.vertices))
        total = float(self.face_areas.sum())
        big = self.rule.spine_min_area_fraction * total if self.rule.spine_min_area_fraction > 0 else 0.0
        did = False
        for part, ls in sorted(per_part.items()):
            sel = self.labels == part
            if self.neck_done[sel].any():
                continue
            self.neck_done[sel] = True
            target, k = attachment_neighbour([(j, n, _loop_area(self.vertices, lv)) for j, n, lv in ls])
            if kinds[target] == SPINE:
                continue
            fids = np.flatnonzero(sel)
            seeds = fids[self.locked[fids]]
            neck = find_neck(self.vertices, self.faces[fids], ls[k][2], ratio,
                             target_vertices=self.faces[seeds].ravel() if len(seeds) else None)
            if neck is None:
                continue
            # keep the pieces beyond the cut that hold the points (else the farthest vertex)
            beyond = np.zeros(len(self.labels), dtype=bool)
            beyond[fids[neck.depth[self.faces[fids]].min(1) >= neck.cut]] = True
            _, comp = label_components(self.twin, beyond.astype(np.int64))
            if len(seeds):
                anchor = seeds
            else:
                fd = neck.depth[self.faces[fids]].max(1)
                anchor = fids[[int(np.argmax(np.where(np.isfinite(fd), fd, -1)))]]
            keep_c = set(comp[anchor[beyond[anchor]]].tolist())
            kept = beyond & np.isin(comp, list(keep_c))
            moved = sel & ~kept
            share = round(float(self.face_areas[moved].sum() / self.face_areas[sel].sum()), 3)
            info = dict(ratio=round(neck.ratio, 3), share_moved=share)
            reason = None
            if not kept.any():
                reason = "nothing beyond the neck holds the spine's points"
            elif len(keep_c) > 1 or self.locked[moved].any():
                # the search stops before the nearest point, so every point lies beyond the cut;
                # points in two pieces there (a second head) would split the spine in two
                reason = "the spine's points lie in more than one piece beyond the neck"
            elif self.tunnel_faces[moved].any():
                reason = "the base holds a tunnel moved out of its parent (D-34)"
            else:
                for c in set(comp[beyond & ~kept].tolist()):
                    if self.face_areas[comp == c].sum() > big and (comp == c).sum() >= self.min_faces:
                        reason = "a piece beyond the neck is big enough to be a spine"
                        break
            if reason is None:
                psel = self.labels == target
                info["height"] = round(base_height(self.vertices, ls[k][2], self.faces[moved],
                                                   neck.base_ring / (2 * np.pi)), 3)
                if info["height"] > NECK_MAX_HEIGHT:
                    reason = "the base stands up off its parent (a foot, not a plate)"
                elif patch_genus(self.faces[psel | moved]) > patch_genus(self.faces[psel]):
                    reason = "the base would add a tunnel to its parent"
            if reason is not None:
                self._case("neck_kept", part, target, reason=reason, **info)
                continue
            self.labels[moved] = target
            self.small_spine_faces[moved] = True
            self.report.merges.append((int(part), int(target), "neck"))
            self._case("neck_moved", part, target, **info)
            did = True
        return did

    def _keep_for_tunnel(self, part, sel, ls, kind, **extra) -> bool:
        """A spine with a tunnel stays a spine (D-9): more than one boundary loop, a
        handle spine, or a surface with genus > 0.  Logged once as ``kind`` with the reason."""
        reason = None
        if len(ls) > 1:
            reason = f"{len(ls)} boundary loops (tunnel or contact)"
        elif self.forced_spine[sel].mean() > 0.5:
            reason = "handle spine"
        else:
            g = patch_genus(self.faces[sel])
            if g > 0:
                reason = f"its surface has genus {g}"
        if reason is None:
            return False
        key = (kind, tuple(np.flatnonzero(sel)[:3].tolist()), int(sel.sum()))
        if key not in self._reported:
            self._reported.add(key)
            self._case(kind, part, ls[0][0], reason=reason, **extra)
        return True

    def merge_fov_caps(self, loops, kinds) -> bool:
        """D-20 (only with ``fov_box``): a spine that reaches the field-of-view box and has no
        neck is a rim piece of a dendrite's flat cut end (low SDF along the cap's rim), so it
        joins its parent.  No neck: a circle as long as its attachment loop has at least
        ``FOV_CAP_MIN_OPENING`` of its surface area (0.5: no deeper than a hemisphere; see the
        caveats at the constant).  Spines with a tunnel are kept, as in D-16.  Both cases log
        the ratio as ``opening``."""
        if self.fov_box is None:
            return False
        (lo, hi), tol = self.fov_box
        ps = self.part_sections()
        per_part: dict[int, list] = defaultdict(list)
        for part, loop, nb in loops:
            if kinds[part] == SPINE and not self.annotated(part, ps):  # D-21: annotated spines are real
                per_part[part].append((int(nb[0]), len(loop.halfedges), loop.vertices))
        did = False
        for part, ls in sorted(per_part.items()):
            sel = self.labels == part
            v = self.vertices[np.unique(self.faces[sel])]
            if np.minimum(v - lo, hi - v).min() > tol:
                continue  # does not reach the box
            cands = [(j, n, _loop_area(self.vertices, lv)) for j, n, lv in ls]
            target, k = attachment_neighbour(cands)
            lv = ls[k][2]
            length = float(np.linalg.norm(self.vertices[lv] - self.vertices[np.roll(lv, 1)], axis=1).sum())
            opening = length**2 / (4 * np.pi) / float(self.face_areas[sel].sum())
            if opening < FOV_CAP_MIN_OPENING:
                continue  # has a neck: a protrusion
            opening = round(opening, 2)
            if kinds[target] == SPINE or self._keep_for_tunnel(part, sel, ls, "fov_cap_kept", opening=opening):
                continue
            self._case("fov_cap_merged", part, target, opening=opening)
            self.small_spine_faces[sel] = True
            self.merge(part, target, "fov_cap")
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
            if len(ls) != 1 or part == self.soma or self.tunnel_faces[self.labels == part].mean() > 0.5:
                continue
            loop, nb = ls[0]
            if part in touched or nb in touched or not self.may_merge(part, nb):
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
            if self.move_bases_to_necks(loops, kinds):
                continue
            if self.merge_small_spines(loops, kinds):
                continue
            if self.merge_fov_caps(loops, kinds):
                continue
            return self.labels, self.soma, kinds, loops
        raise RuntimeError("could not regularize part boundaries; try a larger lambda or min_faces")


def _tet_volume(tris: np.ndarray) -> float:
    """Signed volume of the triangles' cones from the origin."""
    return float(np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2])).sum() / 6.0)


def structure_kinds(
    n: int,
    soma: int,
    area: np.ndarray,
    lim_area: float,
    extent,
    max_len: float | None,
    shared: dict[tuple[int, int], int],
    spine_only: np.ndarray | None = None,
    forced: np.ndarray | None = None,
) -> tuple[list[str], int]:
    """D-15 label rule.  Returns (kind per part, count labelled dendrite by length alone).

    - A *process* is a part too big or too long to be a spine: area above ``lim_area``,
      or ``extent([i])`` above ``max_len`` (``extent`` None: no length limit).  Parts in
      ``forced`` are processes too; parts in ``spine_only`` are never dendrite.
    - Processes and every part on the **widest path** from the soma to one are dendrite.
      The path tree maximizes the narrowest shared boundary along the way (``shared``:
      shared edge count per part pair; ties: fewer hops, then lower id), so a dendrite
      trunk wins over a spine neck that happens to touch both the soma and the trunk.
    - Each remaining connected group of parts is one protrusion: spine, unless the group
      as a whole is too big or too long, then dendrite.
    Thickness is not used: next to the soma a spine base reads as thick as the soma.
    """
    spine_only = np.zeros(n, dtype=bool) if spine_only is None else np.asarray(spine_only, dtype=bool)
    forced = np.zeros(n, dtype=bool) if forced is None else np.asarray(forced, dtype=bool)
    adj: dict[int, dict[int, int]] = defaultdict(dict)
    for (a, b), c in shared.items():
        adj[a][b] = c
        adj[b][a] = c
    too_long = 0

    def reason(ids) -> str | None:
        if float(np.sum(area[list(ids)])) > lim_area:
            return "area"
        if extent is not None and max_len is not None and extent(list(ids)) > max_len:
            return "length"
        return None

    out = [SPINE] * n
    out[soma] = SOMA
    process = []
    for i in range(n):
        if i == soma or spine_only[i]:
            continue
        why = "forced" if forced[i] else reason([i])
        if why is not None:
            process.append(i)
            too_long += why == "length"
    # widest-path tree (max-bottleneck, Prim style) over parts that may be dendrite
    import heapq

    best = {soma: (np.inf, 0)}
    parent = {soma: -1}
    heap = [(-np.inf, 0, soma)]
    done: set[int] = set()
    while heap:
        _, hops, x = heapq.heappop(heap)
        if x in done:
            continue
        done.add(x)
        for y in sorted(adj[x]):
            if y in done or spine_only[y]:
                continue
            cand = (min(best[x][0], adj[x][y]), -(best[x][1] + 1))
            if y not in best or cand > (best[y][0], -best[y][1]):
                best[y] = (cand[0], best[x][1] + 1)
                parent[y] = x
                heapq.heappush(heap, (-cand[0], best[x][1] + 1, y))
    for p in process:
        x = p
        while x not in (-1, soma) and out[x] != DENDRITE:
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
        if len(comp) > 1:
            why = reason(comp)
            if why is not None:
                too_long += why == "length"
                for x in comp:
                    if not spine_only[x]:
                        out[x] = DENDRITE
    return out, too_long


def attachment_neighbour(cands) -> tuple[int, int]:
    """(neighbour, index of the chosen loop) for a spine's loops ``cands``: tuples
    (neighbour, loop length in edges, loop area[, tie]).  The spine attaches to the
    neighbour it shares the most boundary with (D-15: once chunks are merged, the neck
    is inside the part and the base is the widest contact), through its smallest loop
    to that neighbour (D-9).  Ties: lower ``tie`` (if given), then lower neighbour id."""
    total: dict[int, int] = defaultdict(int)
    for c in cands:
        total[c[0]] += c[1]
    j = max(sorted(total), key=lambda q: total[q])
    k = min((i for i, c in enumerate(cands) if c[0] == j),
            key=lambda i: (cands[i][2], cands[i][3] if len(cands[i]) > 3 else 0.0))
    return j, k


def patch_genus(faces: np.ndarray) -> int:
    """Genus of a triangle patch (a face subset of an edge-manifold mesh).

    Uses chi = V - E + F = 2c - 2g - b over the patch's c pieces with b boundary loops.
    A vertex where two fans of patch faces meet only at that point (a pinch) is counted
    once per fan, and boundary loops are traced on that split surface: otherwise a pinch
    reads as a handle (two triangles sharing one vertex would have genus 1)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    def components(n, a, b):
        g = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
        return connected_components(g, directed=False)

    f = np.asarray(faces, dtype=np.int64)
    nf = len(f)
    if nf == 0:
        return 0
    # halfedge 3k+j runs from corner 3k+j to corner 3k+(j+1)%3 of face k
    corner = np.arange(3 * nf)
    nxt = corner - corner % 3 + (corner % 3 + 1) % 3
    vv = f.reshape(-1)
    key = np.sort(np.stack([vv[corner], vv[nxt]], 1), axis=1)
    edges, eid, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    eid = eid.reshape(-1)
    order = np.argsort(eid, kind="stable")
    same = np.flatnonzero(eid[order][:-1] == eid[order][1:])
    h1, h2 = order[same], order[same + 1]  # the two halfedges of each interior edge (opposite ways)
    # corners of one vertex joined across an interior edge: h1's start = h2's end, and vice versa
    n_split, cls = components(3 * nf, np.concatenate([h1, nxt[h1]]), np.concatenate([nxt[h2], h2]))
    pieces = components(nf, h1 // 3, h2 // 3)[0]
    chi = n_split - len(edges) + nf
    bnd = np.flatnonzero(cnt[eid] == 1)
    loops = 0
    if len(bnd):
        a, b = cls[bnd], cls[nxt[bnd]]
        on = np.unique(np.concatenate([a, b]))
        loops = components(len(on), np.searchsorted(on, a), np.searchsorted(on, b))[0]
    return int(round((2 * pieces - chi - loops) / 2))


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
    fov_box: str | np.ndarray | None = None  # D-20: None = off, "auto" = mesh bounding box, or (2, 3) corners
    fov_margin: float = DEFAULT_FOV_MARGIN  # of the box's largest side
    spine_neck_ratio: float = DEFAULT_SPINE_NECK_RATIO  # D-30: a spine starts at its neck; 0 = off


@dataclass
class RegularizeReport:
    faces_moved: int = 0
    pinches_fixed: int = 0
    triple_fixes: int = 0
    spines_relabelled_dendrite: int = 0
    dendrites_relabelled_spine: int = 0
    # parts (sdf rule: thin, small ones) or, under the structure rule, parts and spine groups
    # labelled dendrite by the length limit alone (their area is under the limit)
    too_long_for_spine: int = 0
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
    small_spine_faces: np.ndarray | None = None  # faces D-16 (small spines) and D-20 (FOV caps) merged into a soma/dendrite part
    sections: list[int] | None = None  # D-21: annotated section index per part (-1 none)
    attachment_rule: str = ("spine parent = the neighbour sharing the most boundary with it; attachment = the "
                             "smallest loop to that neighbour (tie: lowest median SDF of the spine faces on the loop)")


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
    seed_section: np.ndarray | None = None,
    section_kinds: list[str] | None = None,
    spine_faces: np.ndarray | None = None,
) -> PartGraph:
    """Regularize part boundaries, label parts and choose attachment/contact junctions (D-9).

    - Every shared boundary is a set of simple loops between exactly two parts.
    - Spines are never merged into the soma or a dendrite because of a handle.
      A spine sharing several loops with its neighbours keeps the loop with the
      smallest cap area as its attachment (its neck); the others are contacts.
    - Handles among soma/dendrite parts are reported; dendrite-dendrite ones are
      merged, soma ones kept as contacts.  Nothing is ever merged into the soma.
    - Attachment junctions form a tree rooted at the soma.

    ``seed_section`` (D-21, point guidance): annotated section per face (-1: none).
    Those faces keep their part, parts of two sections are never merged, and an
    annotated part takes its kind from ``section_kinds``.  Two annotated spines may
    touch; a spine with no soma/dendrite neighbour attaches to a spine.

    ``spine_faces`` (D-34): faces that carry a tunnel moved out of a soma/dendrite part; a part made
    mostly of them is a spine and is not merged away as a dent.
    """
    rule = rule or KindRule()
    report = RegularizeReport()
    r = _Regularizer(np.asarray(faces), twin, np.asarray(labels, dtype=np.int64), soma_part, min_faces, report,
                     sdf=sdf, face_areas=face_areas, rule=rule, vertices=vertices, merge_dents=merge_dents,
                     seed_section=seed_section, section_kinds=section_kinds, spine_faces=spine_faces)
    lab, soma, kinds, loops = r.run()
    n = len(kinds)
    part_section = r.part_sections()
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
    # Spines attach to the neighbour they share the most boundary with, through the
    # smallest loop to it (its neck; ties: lowest median SDF of the spine faces on the loop).
    med_face = sdf
    attach_loop: dict[int, tuple[int, np.ndarray]] = {}
    spine_cands: dict[int, list] = {}
    for i in range(n):
        if kinds[i] != SPINE:
            continue
        cands = []
        for j in adj[i]:
            for owner, lv in pair_loops[(min(i, j), max(i, j))]:
                fs = r.vf[lv].indices
                fs = fs[lab[fs] == i]
                tie = float(np.median(med_face[fs])) if len(fs) else np.inf
                cands.append((j, len(lv), _loop_area(vertices, lv), tie, owner, lv))
        if not cands:
            raise RuntimeError(f"spine part {i} has no neighbour")
        spine_cands[i] = cands

    def attach(i, cands):
        j, k = attachment_neighbour([c[:4] for c in cands])
        _, _, _, _, owner, lv = cands[k]
        parent_old[i] = j
        attach_loop[i] = (owner, lv)

    # A spine attaches to a soma/dendrite neighbour when it has one.  Only annotated
    # spines (D-21) can touch spines alone: they attach to an already attached spine.
    first, later = [], []
    for i, cands in spine_cands.items():
        own = [c for c in cands if kinds[c[0]] != SPINE]
        if own:
            attach(i, own)
            first.append(i)
        else:
            later.append(i)
    order += sorted(first, key=lambda i: order.index(parent_old[i]))
    # D-21: a soma/dendrite piece that touches only spines (a section's stray piece on
    # a spine) attaches to the attached neighbour it shares the most boundary with.
    stray = [i for i in range(n) if kinds[i] != SPINE and i not in parent_old]
    later += stray
    while later:
        placed = set(order)
        ready = [i for i in later if any(j in placed for j in adj[i])]
        if not ready:
            raise RuntimeError(f"parts {later} touch no part attached to the soma")
        for i in ready:
            if i in spine_cands:
                attach(i, [c for c in spine_cands[i] if c[0] in placed])
            else:
                shared = {j: sum(len(lv) for _, lv in pair_loops[(min(i, j), max(i, j))]) for j in adj[i] if j in placed}
                parent_old[i] = max(sorted(shared), key=lambda j: shared[j])
        order += sorted(ready, key=lambda i: order.index(parent_old[i]))
        later = [i for i in later if i not in ready]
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
                     float(r.spine_threshold), report, small_spine_faces=r.small_spine_faces.copy(),
                     sections=[int(part_section[o]) for o in order])
