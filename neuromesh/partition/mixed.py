"""Mixed-part detection (decision D-13): warnings only, the segmentation is unchanged.

A *mixed* part holds anatomy of two kinds, e.g. a spine merged into a dendrite
piece, or a dendrite tip labelled spine.  Without labelled ground truth this
can't be decided, so the detector flags parts whose shape-diameter (SDF)
pattern or position doesn't fit their label.  Signals:

- ``thin_region_in_dendrite``: a dendrite part whose face SDF (log scale,
  area-weighted) splits into two groups (Otsu), the thinner one holding at
  least ``THIN_AREA`` of the part and ``THIN_RATIO`` times thinner than the
  rest: a spine (or spine neck) may have been absorbed.  Plain dendrites are
  unimodal (ratio 1-2.5 on the synthetic neuron).
- ``thick_spine``: a spine with at least ``THICK_AREA`` of its area at an SDF of
  ``THICK_FRACTION`` x its parent's median SDF or more: dendrite material in a
  spine.  Spine heads are thinner than their dendrite.
- ``spine_without_neck_at_bounds``: a spine that reaches the mesh bounding box
  and has no thin neck (no SDF split at ``NECK_RATIO`` or more): likely the
  end cap of a dendrite cut off at the field of view.
- ``tunnel_in_non_spine``: a soma or dendrite part whose surface has genus > 0.
  Tunnels occur only in spines, so a tunnel there is most likely spine tissue (a neck
  or foot fused with the dendrite) inside the part.  On cell_wrapped_simplified_1cc.obj
  the dendrite parts carry 15, mostly thin and at spine feet; the soma has none.  The
  count only (no location).  ``tunnels_in_non_spine`` in the log is the total, a
  target for later work to bring to 0.
- ``plane_volume_change``: in plane mode, a part whose volume differs from its
  edge-mode volume by more than ``VOLUME_CHANGE``: the plane cuts moved a lot
  of surface between parts (each part is limited to 25%).  Both volumes close
  the part with fan caps on its loops, so they compare like with like.
"""

from __future__ import annotations

import numpy as np

THIN_AREA = 0.10
THIN_RATIO = 4.0
THICK_FRACTION = 0.75
THICK_AREA = 0.25
NECK_RATIO = 3.0
BOUNDS_TOLERANCE = 0.002  # of the bounding box's largest side
VOLUME_CHANGE = 0.15
MIN_FACES = 10


def _otsu_log(values: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    """(area fraction of the thin group, thick/thin ratio of geometric means)."""
    x = np.log(np.maximum(values, 1e-12))
    o = np.argsort(x, kind="stable")
    x, w = x[o], weights[o]
    total = w.sum()
    if len(x) < 2 or total <= 0 or np.ptp(x) == 0:
        return 0.0, 1.0
    cw = np.cumsum(w)[:-1]
    cx = np.cumsum(w * x)
    w0 = cw / total
    with np.errstate(divide="ignore", invalid="ignore"):
        m0 = cx[:-1] / cw
        m1 = (cx[-1] - cx[:-1]) / (total - cw)
        between = w0 * (1 - w0) * (m0 - m1) ** 2
    between = np.nan_to_num(between, nan=-1.0)
    k = int(np.argmax(between))
    return float(w0[k]), float(np.exp(m1[k] - m0[k]))


def detect_mixed_parts(
    vertices: np.ndarray,
    faces: np.ndarray,
    face_parts: np.ndarray,
    face_sdf: np.ndarray,
    kinds: list[str],
    parent: dict[int, int],
    bounds: np.ndarray,
    edge_volumes: dict[int, float] | None = None,
    volumes: dict[int, float] | None = None,
) -> list[dict]:
    """Warnings, one dict per flagged (part, signal): ``part``, ``label``, ``signal``, ``detail``.

    ``face_parts`` / ``face_sdf`` are per face of (vertices, faces); ``parent`` maps a
    part to its attachment parent; ``bounds`` is the input's (2, 3) bounding box.
    ``edge_volumes`` and ``volumes`` (part -> closed volume) enable the plane signal.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    lab = np.asarray(face_parts)
    sdf = np.asarray(face_sdf, dtype=np.float64)
    area = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    order = np.argsort(lab, kind="stable")
    cuts = np.searchsorted(lab[order], np.arange(len(kinds) + 1))
    faces_of = [order[cuts[i] : cuts[i + 1]] for i in range(len(kinds))]
    median = [float(np.median(sdf[fi])) if len(fi) else np.nan for fi in faces_of]
    bounds = np.asarray(bounds, dtype=np.float64)
    tol = BOUNDS_TOLERANCE * float(np.ptp(bounds, axis=0).max())
    out: list[dict] = []

    def flag(i, signal, detail, **extra):
        out.append({"part": int(i), "label": kinds[i], "signal": signal, "detail": detail, **extra})

    from .merge import patch_genus

    for i, kind in enumerate(kinds):
        fi = faces_of[i]
        if kind != "spine" and len(fi):
            g = patch_genus(f[fi])
            if g > 0:
                flag(i, "tunnel_in_non_spine",
                     f"its surface has {g} tunnel(s) (genus {g}); tunnels occur only in spines, so spine "
                     f"tissue is likely inside it", tunnels=g)
        if len(fi) < MIN_FACES:
            continue
        thin, ratio = _otsu_log(sdf[fi], area[fi])
        if kind == "dendrite" and thin >= THIN_AREA and ratio >= THIN_RATIO:
            flag(i, "thin_region_in_dendrite",
                 f"{thin:.0%} of its area is {ratio:.1f}x thinner than the rest (a spine merged in?)")
        if kind == "spine":
            p = parent.get(i)
            if p is not None and np.isfinite(median[p]) and median[p] > 0:
                a = area[fi]
                thick = float(a[sdf[fi] >= THICK_FRACTION * median[p]].sum() / max(a.sum(), 1e-300))
                if thick >= THICK_AREA:
                    flag(i, "thick_spine",
                         f"{thick:.0%} of its area is as thick as {THICK_FRACTION:g}x its parent {p}'s median "
                         f"(dendrite material in a spine?)")
            pv = v[np.unique(f[fi])]
            at_bounds = min(np.abs(pv - bounds[0]).min(), np.abs(pv - bounds[1]).min()) <= tol
            if at_bounds and ratio < NECK_RATIO:
                flag(i, "spine_without_neck_at_bounds",
                     "reaches the mesh bounding box and has no thin neck (a cut-off dendrite end?)")
        if edge_volumes and volumes and edge_volumes.get(i, 0) > 0 and i in volumes:
            change = volumes[i] / edge_volumes[i] - 1.0
            if abs(change) > VOLUME_CHANGE:
                flag(i, "plane_volume_change",
                     f"plane cuts changed its volume by {change:+.0%} against edge mode")
    return out
