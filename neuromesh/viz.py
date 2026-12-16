"""Interactive 3D viewer for a ``neuromesh-partition`` results folder (D-24).

``build_viewer(results_dir, out_html)`` writes one self-contained HTML page (plotly.js inlined, no
server or internet needed) that shows every part coloured by its label, lets a person relabel parts
by clicking them, and plots the parts' thickness (SDF).  Optional layers: the junction points, the
annotated points of ``--points`` runs (``points.json``) and, with ``holes=True``, the tunnels (holes)
inside soma and dendrite parts, found by :func:`locate_tunnels`.

Needs plotly (``pip install neuromesh[viz]``).  From the command line::

    neuromesh-view out/ -o out/viewer.html --holes --open
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import sys
import webbrowser
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .partition.merge import patch_genus

LABEL_COLORS = {"soma": "#8a9096", "dendrite": "#1f6fd1", "spine": "#e8590c", "unsure": "#9b59b6"}
POINT_STATUS = (  # (key, legend name, colour)
    ("agrees", "Points: on their own section", "#1a7f37"),
    ("disagrees", "Points: on another section", "#cf222e"),
    ("unresolved", "Points: unresolved", "#bf8700"),
    ("unused", "Points: not used (too far from the surface)", "#8c959f"),
)
HIST_BINS = 60


class ViewerError(RuntimeError):
    """The results folder cannot be shown (missing files, or plotly not installed)."""


def _plotly():
    try:
        import plotly.graph_objects as go
        import plotly.offline
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ViewerError(
            "the viewer needs plotly: install it with  pip install \"neuromesh[viz]\"  "
            "(or  uv sync --extra viz)") from exc
    return go, plotly.offline


# --------------------------------------------------------------------------- tunnels

def locate_tunnels(vertices: np.ndarray, faces: np.ndarray, *, genus: int | None = None,
                   candidates: int = 600, seed: int = 0) -> list[tuple[np.ndarray, float]]:
    """Where the tunnels (handles) of a closed part are: up to ``genus`` (centre, radius) spots.

    A spot is the centre of a ball whose crop of the surface (the faces with their centre inside)
    already has genus > 0, so the handle lies within it.  Balls are tried around ``candidates``
    random face centres with radii doubling from four mean edge lengths up to the part's size;
    the smallest hits win, and spots closer than 1.5 radii to a chosen one are dropped as the
    same tunnel.  ``genus`` defaults to the part's own genus.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    g = patch_genus(f) if genus is None else int(genus)
    if g <= 0 or len(f) == 0:
        return []
    centres = v[f].mean(axis=1)
    tree = cKDTree(centres)
    edge = float(np.linalg.norm(v[f[:, 0]] - v[f[:, 1]], axis=1).mean())
    size = float(np.linalg.norm(v.max(0) - v.min(0)))
    radii = [4.0 * edge]
    while radii[-1] < size:
        radii.append(radii[-1] * 2.0)
    rng = np.random.default_rng(seed)
    cand = rng.choice(len(f), size=min(candidates, len(f)), replace=False)
    hits: list[tuple[float, np.ndarray]] = []
    for r in radii:
        for c in cand:
            idx = tree.query_ball_point(centres[c], r)
            if len(idx) >= 8 and patch_genus(f[idx]) > 0:
                hits.append((r, centres[c]))
        if len(hits) >= 3 * g:
            break
    spots: list[tuple[np.ndarray, float]] = []
    for r, c in sorted(hits, key=lambda h: h[0]):
        if all(np.linalg.norm(c - s) > 1.5 * max(r, sr) for s, sr in spots):
            spots.append((c, r))
        if len(spots) >= g:
            break
    return spots


def tunnel_spots(results_dir: str | Path, *, verbose: bool = False) -> list[dict]:
    """Tunnels inside the soma and dendrite parts of a results folder (spines may keep theirs).

    One record per spot: name (T1, T2, ...), part, label, centre, radius, nearest spine part and
    its distance (mesh units)."""
    run = Path(results_dir)
    parts = _read_parts(run)
    meshes = {p["id"]: _load_part(run, p) for p in parts}
    spine_ids = [p["id"] for p in parts if p["label"] == "spine"]
    spine_tree = spine_owner = None
    if spine_ids:
        sv = np.vstack([meshes[i].vertices for i in spine_ids])
        spine_owner = np.concatenate([np.full(len(meshes[i].vertices), i) for i in spine_ids])
        spine_tree = cKDTree(sv)
    spots = []
    for p in parts:
        if p["label"] == "spine":
            continue
        m = meshes[p["id"]]
        found = locate_tunnels(m.vertices, m.faces)
        if verbose and found:
            print(f"[neuromesh-view] part {p['id']} ({p['label']}): {len(found)} hole(s)", flush=True)
        for c, r in found:
            rec = {"part": p["id"], "label": p["label"], "centre": [round(float(x), 3) for x in c],
                   "radius": round(float(r), 3), "nearest_spine": None, "nearest_spine_dist": None}
            if spine_tree is not None:
                d, k = spine_tree.query(c)
                rec["nearest_spine"] = int(spine_owner[k])
                rec["nearest_spine_dist"] = round(float(d), 3)
            spots.append(rec)
    for i, s in enumerate(spots, 1):
        s["name"] = f"T{i}"
    return spots


# --------------------------------------------------------------------------- reading a results folder

def _read_parts(run: Path) -> list[dict]:
    pj = run / "parts.json"
    if not pj.exists():
        raise ViewerError(f"{run} has no parts.json: is it a neuromesh-partition output folder?")
    data = json.loads(pj.read_text())
    return data["parts"] if isinstance(data, dict) else data


def _load_part(run: Path, p: dict) -> trimesh.Trimesh:
    path = run / p["file"]
    if not path.exists():
        raise ViewerError(f"part {p['id']}: {path} is missing")
    return trimesh.load(path, process=False, force="mesh")


def _log_values(run: Path) -> dict[str, str]:
    """``key value`` lines of partition_log.txt (the first word is the key)."""
    out: dict[str, str] = {}
    log = run / "partition_log.txt"
    if log.exists():
        for line in log.read_text().splitlines():
            if line and not line.startswith((" ", "#")) and " " in line:
                k, v = line.split(" ", 1)
                out.setdefault(k, v)
    return out


def _float(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _face_sdf(run: Path, parts: list[dict]) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]] | None:
    """Per part: (SDF per surface face, SDF values for its histogram), or None if the run has none.

    Reads ``face_sdf.npz`` (written by ``PartitionResult.save``) or the prototype's ``sdf_extra.npz``."""
    fs = run / "face_sdf.npz"
    if fs.exists():
        surface = np.load(fs)["surface"].astype(np.float64)
        counts = [int(p["faces"]) for p in parts]
        if len(surface) != sum(counts):
            raise ViewerError(f"{fs} has {len(surface)} values but parts.json lists {sum(counts)} surface faces")
        split = np.split(surface, np.cumsum(counts)[:-1])
        per = {p["id"]: s for p, s in zip(parts, split)}
        return per, per
    extra = run / "sdf_extra.npz"
    if extra.exists():
        z = np.load(extra)
        face = {p["id"]: z[f"part_face_sdf_{p['id']}"].astype(np.float64)[: int(p["faces"])] for p in parts}
        hist = {p["id"]: z[f"part_input_sdf_{p['id']}"].astype(np.float64) for p in parts}
        return face, hist
    return None


def _thresholds(run: Path) -> dict:
    log = _log_values(run)
    meta = {}
    if (run / "sdf_meta.json").exists():
        meta = json.loads((run / "sdf_meta.json").read_text())
    pick = lambda k: _float(log.get(k, meta.get(k)))  # noqa: E731
    return {"spineCut": pick("spine_sdf_threshold"), "mergeCut": pick("merge_spine_sdf_threshold"),
            "rule": log.get("spine_rule") or meta.get("spine_rule") or ""}


def short_section(section: str | None) -> str:
    """"spine TS28" -> "TS28", "dendrite 3" -> "D3", "soma" -> "soma"."""
    if not section:
        return ""
    m = re.fullmatch(r"spine (\S+)", section)
    if m:
        return m.group(1)
    m = re.fullmatch(r"dendrite (\S+)", section)
    if m:
        return "D" + m.group(1)
    return section


def _point_status(r: dict) -> str:
    if not r.get("used", True):
        return "unused"
    if r.get("agrees"):
        return "agrees"
    return "unresolved" if r.get("unresolved") else "disagrees"


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


# --------------------------------------------------------------------------- the page

def build_viewer(results_dir: str | Path, out_html: str | Path | None = None, *, title: str | None = None,
                 holes: bool = False, points: bool = True, verbose: bool = False) -> Path:
    """Write the viewer page for a results folder and return its path.

    ``out_html`` defaults to ``<results_dir>/viewer.html``.  ``holes``: also find and mark the tunnels
    inside soma and dendrite parts (takes a while on a big cell).  ``points``: show the annotated
    points when the folder has a ``points.json``.
    """
    go, offline = _plotly()
    from ._viewer_page import PAGE

    run = Path(results_dir)
    out = Path(out_html) if out_html is not None else run / "viewer.html"
    title = title or run.resolve().name
    parts = _read_parts(run)
    if not parts:
        raise ViewerError(f"{run}/parts.json lists no parts")
    junctions = []
    if (run / "junctions.json").exists():
        junctions = json.loads((run / "junctions.json").read_text())["junctions"]
    sdf = _face_sdf(run, parts)
    cuts = _thresholds(run)
    total_area = sum(float(p["area"]) for p in parts) or 1.0

    parent, children = {}, {p["id"]: [] for p in parts}
    for j in junctions:
        if j["kind"] == "attachment":
            a, b = j["parts"]
            parent[b] = a
            children.setdefault(a, []).append(b)

    point_recs, points_unplaced = [], 0
    if points and (run / "points.json").exists():
        all_recs = json.loads((run / "points.json").read_text())["points"]
        point_recs = [r for r in all_recs if r.get("position")]
        points_unplaced = len(all_recs) - len(point_recs)  # runs from before positions were saved
    on_part: dict[int, dict[str, int]] = {}
    for r in point_recs:
        if r.get("used", True) and r.get("part") is not None:
            c = on_part.setdefault(int(r["part"]), {"agree": 0, "other": 0})
            c["agree" if r.get("agrees") else "other"] += 1

    # SDF colour range and histogram bins, on log10 SDF
    sdf_info = None
    if sdf is not None:
        allv = np.concatenate([v for v in sdf[1].values() if len(v)] or [np.zeros(0)])
        allv = allv[np.isfinite(allv) & (allv > 0)]
        if len(allv):
            lo = max(float(np.percentile(allv, 0.1)), 1e-6)
            hi = max(float(allv.max()), lo * 1.0001)
            bins = np.logspace(np.log10(lo), np.log10(hi), HIST_BINS + 1)
            c_lo, c_hi = np.log10(np.percentile(np.clip(allv, lo, None), [1, 99]))
            if c_hi <= c_lo:
                c_hi = c_lo + 1e-3
            sdf_info = {"bins": bins.tolist(), "cmin": float(c_lo), "cmax": float(c_hi), **cuts}
        else:
            sdf = None

    traces, meta = [], []
    for p in parts:
        m = _load_part(run, p)
        v = np.asarray(m.vertices, dtype=np.float32)
        f = np.asarray(m.faces, dtype=np.int32)
        traces.append(go.Mesh3d(
            x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2],
            color=LABEL_COLORS.get(p["label"], "#888"), opacity=1.0, flatshading=False, showlegend=False,
            lighting=dict(ambient=0.45, diffuse=0.8, specular=0.15, roughness=0.6),
            lightposition=dict(x=1e5, y=1e5, z=1e5), name=f"part {p['id']}", hoverinfo="none",
        ))
        rec = {
            "id": p["id"], "orig": p["label"], "faces": int(p["faces"]), "nFaces": len(f),
            "areaPct": round(100 * float(p["area"]) / total_area, 3), "sdf": round(float(p["mean_sdf"]), 4),
            "parent": parent.get(p["id"]), "children": children.get(p["id"], []),
            "section": p.get("section"), "points": on_part.get(p["id"]),
        }
        if p.get("has_points") is False and p["label"] == "spine":
            rec["noPoints"] = True  # D-28: a "spine NP<n>"
        if sdf is not None:
            face, hist_vals = sdf[0][p["id"]], sdf[1][p["id"]]
            ok = hist_vals[np.isfinite(hist_vals)]
            med = float(np.median(ok)) if len(ok) else float(p["mean_sdf"])
            full = np.full(len(f), med)  # caps (faces after the surface ones) take the part median
            n = min(len(face), len(f))
            full[:n] = np.where(np.isfinite(face[:n]), face[:n], med)
            lg = np.log10(np.clip(full, 1e-12, None))
            q = np.clip(np.round((lg - sdf_info["cmin"]) / (sdf_info["cmax"] - sdf_info["cmin"]) * 255), 0, 255)
            rec["median"] = round(med, 5)
            rec["faceLog"] = _b64(q.astype(np.uint8))  # log10 SDF per face, 0..255 over [cmin, cmax]
            b = sdf_info["bins"]
            rec["hist"] = np.histogram(np.clip(ok, b[0], b[-1]), b)[0].tolist()
        else:
            rec["median"] = round(float(p["mean_sdf"]), 5)
        meta.append(rec)
    n_mesh = len(traces)

    for kind, color, symbol, name in (("attachment", "black", "circle", "Junctions: attachments"),
                                      ("contact", "#d6249f", "diamond", "Junctions: contacts")):
        js = [j for j in junctions if j["kind"] == kind and j.get("point") is not None]
        if js:
            pts = np.array([j["point"] for j in js], dtype=np.float32)
            traces.append(go.Scatter3d(
                x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="markers", name=name, visible="legendonly",
                marker=dict(size=4, color=color, symbol=symbol, line=dict(width=1, color="white")),
                hovertext=[f"junction {j['id']} ({kind}): parts {j['parts'][0]} and {j['parts'][1]}, "
                           f"{j.get('mode', '')} cut" for j in js],
                hoverinfo="text"))

    n_holes = None
    if holes:
        spots = tunnel_spots(run, verbose=verbose)
        n_holes = len(spots)
        if spots:
            pts = np.array([s["centre"] for s in spots])
            traces.append(go.Scatter3d(
                x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="markers+text", name="Holes (tunnels) in soma/dendrites",
                text=[s["name"] for s in spots], textposition="top center", textfont=dict(size=13, color="#d00000"),
                marker=dict(size=9, color="rgba(255,0,0,0.25)", symbol="circle", line=dict(width=3, color="#d00000")),
                hovertext=[f"{s['name']}: hole inside {s['label']} part {s['part']}"
                           + (f"<br>nearest spine: part {s['nearest_spine']}, {s['nearest_spine_dist']:.0f} units away"
                              if s["nearest_spine"] is not None else "") for s in spots],
                hoverinfo="text"))

    if point_recs:
        for key, name, color in POINT_STATUS:
            rs = [r for r in point_recs if _point_status(r) == key]
            if not rs:
                continue
            pts = np.array([r["position"] for r in rs], dtype=np.float32)
            hover = []
            for r in rs:
                h = f"{r.get('object_name', '')} (row {r.get('row')})<br>section: {r.get('section')}"
                if r.get("part") is not None:
                    h += f"<br>lands on part {r['part']} ({r.get('part_label')}, section {r.get('part_section') or 'none'})"
                h += f"<br>{r.get('distance')} units from the surface"
                if r.get("distance_nm") is not None:
                    h += f" ({r['distance_nm']:.0f} nm)"
                h += f"<br>{name.split(': ', 1)[1]}"
                if r.get("unresolved"):
                    h += f": {r['unresolved']}"
                hover.append(h)
            traces.append(go.Scatter3d(
                x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="markers", name=name,
                marker=dict(size=3 if key == "agrees" else 4, color=color, line=dict(width=0)),
                hovertext=hover, hoverinfo="text"))

    sec_parts = [p for p in parts if p.get("section")]
    if sec_parts:
        cs = []
        for p in sec_parts:
            m = _load_part(run, p)
            vv = np.asarray(m.vertices)
            c = vv.mean(axis=0)
            cs.append(vv[np.argmin(np.linalg.norm(vv - c, axis=1))])  # a surface point near the middle
        cs = np.array(cs, dtype=np.float32)
        traces.append(go.Scatter3d(
            x=cs[:, 0], y=cs[:, 1], z=cs[:, 2], mode="text", name="Section names", showlegend=False,
            text=[short_section(p["section"]) for p in sec_parts],
            # D-28: names of spines with no points ("NP3") in grey, the annotated ones in black
            textfont=dict(size=11, color=["#8c959f" if p.get("has_points") is False else "#1f2328"
                                          for p in sec_parts]),
            hovertext=[f"part {p['id']}: section {p['section']}"
                       + (" (no points on it)" if p.get("has_points") is False else "") for p in sec_parts],
            hoverinfo="text"))

    fig = go.Figure(traces)
    fig.update_layout(
        scene=dict(aspectmode="data", xaxis=dict(visible=False), yaxis=dict(visible=False),
                   zaxis=dict(visible=False), bgcolor="white"),
        legend=dict(x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.7)"), margin=dict(l=0, r=0, t=0, b=0),
        uirevision="keep")

    run_id = run_hash(parts)
    config = {"title": title, "key": f"{title}-{run_id}", "run": run_id, "nMesh": n_mesh, "colors": LABEL_COLORS,
              "sdf": sdf_info, "holes": n_holes, "points": len(point_recs), "pointsUnplaced": points_unplaced,
              "source": str((run / "parts.json").as_posix())}
    fill = {"PLOTLYJS": offline.get_plotlyjs(), "FIG": _script_safe(fig.to_json()),
            "META": _script_json(meta), "CONFIG": _script_json(config), "TITLE": _html_escape(title)}
    # one pass, so a placeholder word inside the inserted data is never replaced in turn
    page = re.sub(r"__(PLOTLYJS|FIG|META|CONFIG|TITLE)__", lambda m: fill[m.group(1)], PAGE)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out


def run_hash(parts: list[dict]) -> str:
    """Short fingerprint of a run (each part's id, label and face count): the page stores the person's
    labels under it, so a rerun into a folder of the same name starts clean."""
    sig = json.dumps([[p["id"], p["label"], int(p["faces"])] for p in parts], separators=(",", ":"))
    return hashlib.sha1(sig.encode()).hexdigest()[:12]


def _script_safe(js: str) -> str:
    """JSON text that cannot end the inline <script> it sits in ("<\\/" is the same string in JSON and JS)."""
    return js.replace("</", "<\\/").replace("<!--", "<\\u0021--")


def _script_json(x) -> str:
    return _script_safe(json.dumps(x))


def _html_escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# --------------------------------------------------------------------------- command line

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="neuromesh-view",
        description="Build an interactive 3D page (one HTML file) from a neuromesh-partition results folder: "
        "parts coloured by label, click to relabel, thickness (SDF) charts, junctions, annotated points.")
    ap.add_argument("results_dir", help="the --output-dir of neuromesh-partition")
    ap.add_argument("-o", "--output", help="HTML file to write (default: <results_dir>/viewer.html)")
    ap.add_argument("--title", help="title shown on the page (default: the folder name)")
    ap.add_argument("--holes", action="store_true",
                    help="also find and mark the tunnels (holes) inside soma and dendrite parts (slow on big cells)")
    ap.add_argument("--no-points", dest="points", action="store_false",
                    help="leave out the annotated points even if the folder has points.json")
    ap.add_argument("--open", action="store_true", help="open the page in the web browser when done")
    args = ap.parse_args(argv)
    try:
        out = build_viewer(args.results_dir, args.output, title=args.title, holes=args.holes,
                           points=args.points, verbose=True)
    except ViewerError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"[neuromesh-view] wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    if args.open:
        webbrowser.open(out.resolve().as_uri())
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
