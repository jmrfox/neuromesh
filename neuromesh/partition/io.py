"""Mesh input checks and repair (R1), sidecar files, and exact OBJ output."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh
from scipy.sparse.csgraph import connected_components

from .polygon import triangulate_loop
from .topology import NonSimpleLoopError, halfedges, trace_loops

SDF_HEADER = "# neuromesh-sdf v1"
SEG_HEADER = "# neuromesh-seg v1"


class InputMeshError(ValueError):
    """The input is not one closed, consistently wound triangle mesh."""


@dataclass
class InputReport:
    """What load/validation found and changed."""

    source: str = "<mesh>"
    vertices: int = 0
    faces: int = 0
    components: int = 1
    components_dropped: int = 0
    faces_dropped: int = 0
    inverted: bool = False
    repaired: bool = False
    holes_filled: int = 0
    notes: list[str] = field(default_factory=list)


def _edge_counts(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unique undirected edges, how many faces use each, and the inverse map per halfedge."""
    e = np.sort(np.stack(halfedges(faces), axis=1), axis=1)
    uniq, inverse, counts = np.unique(e, axis=0, return_inverse=True, return_counts=True)
    return uniq, counts, inverse.reshape(-1)


def _components(faces: np.ndarray, n_vertices: int) -> tuple[int, np.ndarray]:
    """Edge-connected components of faces.

    Faces that only touch at a vertex count as separate pieces: parts are
    joined through shared edges, so a bowtie vertex cannot hold a cell together.
    Works for non-manifold input too (any shared edge connects).
    """
    import scipy.sparse as sp

    f = np.asarray(faces)
    _, _, inverse = _edge_counts(f)
    face_of = np.repeat(np.arange(len(f)), 3)
    n_edges = int(inverse.max()) + 1 if len(inverse) else 0
    inc = sp.csr_matrix((np.ones(len(inverse)), (face_of, inverse)), shape=(len(f), n_edges))
    return connected_components(inc @ inc.T, directed=False)


def _keep_faces(mesh: trimesh.Trimesh, keep: np.ndarray) -> trimesh.Trimesh:
    m = trimesh.Trimesh(mesh.vertices, mesh.faces[keep], process=False)
    m.remove_unreferenced_vertices()
    return m


def _largest_component(mesh: trimesh.Trimesh) -> tuple[trimesh.Trimesh, int, int]:
    n, comp = _components(mesh.faces, len(mesh.vertices))
    if n <= 1:
        return mesh, 1, 0
    sizes = np.bincount(comp)
    big = int(np.argmax(sizes))
    keep = comp == big
    return _keep_faces(mesh, keep), n, int((~keep).sum())


def _fill_holes(mesh: trimesh.Trimesh) -> tuple[trimesh.Trimesh, int]:
    """Cap every boundary loop with a triangulation following the surrounding winding."""
    faces = mesh.faces
    e_sorted, counts, inverse = _edge_counts(faces)
    boundary_he = np.flatnonzero(counts[inverse] == 1)
    if len(boundary_he) == 0:
        return mesh, 0
    src, tgt = halfedges(faces)
    loops = trace_loops(boundary_he, src, tgt)
    verts = mesh.vertices.copy()
    new_faces = [faces]
    extra = []
    for loop in loops:
        # The hole patch must run each boundary edge the other way: reverse the loop.
        lv = loop.vertices[::-1]
        tri = triangulate_loop(verts[lv])
        idx = np.concatenate([lv, [len(verts) + len(extra)]]) if tri.center is not None else lv
        if tri.center is not None:
            extra.append(tri.center)
        new_faces.append(idx[tri.triangles])
    if extra:
        verts = np.vstack([verts, np.asarray(extra)])
    return trimesh.Trimesh(verts, np.vstack(new_faces), process=False), len(loops)


def _drop_nonmanifold(mesh: trimesh.Trimesh) -> tuple[trimesh.Trimesh, int]:
    """Remove faces on edges used by more than two faces, and faces around pinch vertices."""
    faces = mesh.faces
    _, counts, inverse = _edge_counts(faces)
    bad_face = (counts[inverse] > 2).reshape(-1, 3).any(axis=1)
    # Boundary pinch vertices: a vertex that starts two boundary halfedges.
    src, _ = halfedges(faces)
    b = counts[inverse] == 1
    if b.any():
        s = src[b]
        u, c = np.unique(s, return_counts=True)
        pinch = u[c > 1]
        if len(pinch):
            bad_face |= np.isin(faces, pinch).any(axis=1)
    if not bad_face.any():
        return mesh, 0
    return _keep_faces(mesh, ~bad_face), int(bad_face.sum())


def repair_mesh(mesh: trimesh.Trimesh, report: InputReport, max_rounds: int = 10) -> trimesh.Trimesh:
    """Best-effort repair: drop non-manifold faces, keep the largest piece, fill holes."""
    m = mesh
    for _ in range(max_rounds + 1):
        # Re-merge first and test after merging, so the result is stable under
        # the vertex merge that validation (and trimesh loading) applies.
        m = trimesh.Trimesh(m.vertices, m.faces, process=True)
        m.update_faces(m.unique_faces())
        m.remove_unreferenced_vertices()
        if m.is_watertight and m.is_winding_consistent and _components(m.faces, len(m.vertices))[0] == 1:
            break
        m, dropped = _drop_nonmanifold(m)
        report.faces_dropped += dropped
        m, n_comp, dropped = _largest_component(m)
        if n_comp > 1:
            report.components_dropped += n_comp - 1
            report.faces_dropped += dropped
        try:
            m, filled = _fill_holes(m)
        except NonSimpleLoopError:
            continue  # the next round drops the faces around the pinch
        report.holes_filled += filled
    trimesh.repair.fix_winding(m)
    report.repaired = True
    return m


def validate_mesh(
    mesh: trimesh.Trimesh,
    *,
    repair: bool = False,
    keep_largest: bool = False,
    source: str = "<mesh>",
) -> tuple[trimesh.Trimesh, InputReport]:
    """Check R1 and return a clean copy plus a report.

    The input must be one connected, closed, consistently wound triangle mesh.
    ``keep_largest`` drops all but the largest connected piece; ``repair`` also
    removes non-manifold faces and fills holes.  An inside-out mesh is flipped.
    """
    report = InputReport(source=source)
    # Zero-area faces are kept: they can be needed to keep the surface closed.
    m = trimesh.Trimesh(np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces), process=True)
    m.remove_unreferenced_vertices()
    n_comp, _ = _components(m.faces, len(m.vertices))
    report.components = n_comp
    if n_comp > 1:
        if not (keep_largest or repair):
            raise InputMeshError(
                f"{source}: mesh has {n_comp} connected pieces; pass keep_largest=True "
                "(--keep-largest) to keep only the largest, or repair=True (--repair)"
            )
        m, _, dropped = _largest_component(m)
        report.components_dropped = n_comp - 1
        report.faces_dropped += dropped
    if not (m.is_watertight and m.is_winding_consistent):
        if not repair:
            _, counts, _ = _edge_counts(m.faces)
            raise InputMeshError(
                f"{source}: mesh is not closed and manifold ({int((counts == 1).sum())} boundary "
                f"edges, {int((counts > 2).sum())} edges shared by more than two faces); "
                "pass repair=True (--repair) to attempt a repair"
            )
        m = repair_mesh(m, report)
        if not (m.is_watertight and m.is_winding_consistent):
            raise InputMeshError(f"{source}: repair did not produce a closed manifold mesh")
    if m.volume < 0:
        m.invert()
        report.inverted = True
        report.notes.append("faces were inside-out; flipped")
    if not m.is_volume:
        raise InputMeshError(f"{source}: mesh does not enclose a valid volume")
    report.vertices = len(m.vertices)
    report.faces = len(m.faces)
    return m, report


def load_mesh(path: str | os.PathLike, *, repair: bool = False, keep_largest: bool = False):
    """Read any mesh trimesh can read and validate it (see ``validate_mesh``).

    A missing or unreadable file raises ``InputMeshError``."""
    if not os.path.isfile(path):
        raise InputMeshError(f"{path}: file not found")
    try:
        loaded = trimesh.load(str(path), force="mesh", process=False)
    except Exception as exc:  # trimesh raises many kinds for unreadable files
        raise InputMeshError(f"{path}: could not read a mesh ({type(exc).__name__}: {exc})") from exc
    if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
        raise InputMeshError(f"{path}: no triangle mesh found")
    return validate_mesh(loaded, repair=repair, keep_largest=keep_largest, source=str(path))


# --------------------------------------------------------------------------- sidecars


def _write_sidecar(path, header: str, values, fmt) -> None:
    values = np.asarray(values)
    with open(path, "w", newline="\n") as fh:
        fh.write(f"{header}\nfaces {len(values)}\n")
        fh.write("\n".join(fmt(v) for v in values.tolist()))
        fh.write("\n")


def _read_sidecar(path, header: str, n_faces: int | None, dtype):
    with open(path, "r") as fh:
        first = fh.readline().rstrip("\r\n")
        if first != header:
            raise ValueError(f"{path}: invalid header {first!r}, expected {header!r}")
        parts = fh.readline().split()
        if len(parts) != 2 or parts[0] != "faces":
            raise ValueError(f"{path}: invalid face count line")
        count = int(parts[1])
        if n_faces is not None and count != n_faces:
            raise ValueError(f"{path}: sidecar has {count} faces, mesh has {n_faces}")
        values = np.loadtxt(fh, dtype=dtype, ndmin=1)
    if len(values) != count:
        raise ValueError(f"{path}: expected {count} values, found {len(values)}")
    return values


def write_sdf(path, values) -> None:
    """Write a ``.sdf`` sidecar in the C++ format (one value per face)."""
    _write_sidecar(path, SDF_HEADER, np.asarray(values, dtype=np.float64), lambda v: f"{v:.6g}")


def read_sdf(path, n_faces: int | None = None) -> np.ndarray:
    return _read_sidecar(path, SDF_HEADER, n_faces, np.float64)


def write_seg(path, labels) -> None:
    """Write a ``.seg`` sidecar in the C++ format (one segment id per face)."""
    _write_sidecar(path, SEG_HEADER, np.asarray(labels, dtype=np.int64), str)


def read_seg(path, n_faces: int | None = None) -> np.ndarray:
    return _read_sidecar(path, SEG_HEADER, n_faces, np.int64)


# --------------------------------------------------------------------------- OBJ


def write_obj(path, vertices: np.ndarray, faces: np.ndarray, header: str | None = None) -> None:
    """Write an OBJ whose coordinates read back bit for bit (17 significant digits)."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64) + 1
    with open(Path(path), "w", newline="\n") as fh:
        if header:
            for line in header.splitlines():
                fh.write(f"# {line}\n")
        fh.write("".join(f"v {a!r} {b!r} {c!r}\n" for a, b, c in v.tolist()))
        fh.write("".join(f"f {a} {b} {c}\n" for a, b, c in f.tolist()))
