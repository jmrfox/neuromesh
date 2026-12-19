# neuromesh

Neuron-centric mesh operations. The main tool, `neuromesh.partition`, splits a closed, single-piece neuron
surface mesh into closed parts labelled **soma**, **dendrite** or **spine**. Each pair of parts that touch shares an
identical flat (or edge-following) cap, and a junction record describes every cut, ready for a compartmental model
such as NEURON.

It is a pure-Python port and extension of the C++/CGAL tools in `neuromesh-cgal` (`mesh_segmentation`,
`mesh_partition`). It needs no CGAL and runs on Windows, macOS and Linux.

## Install

```sh
uv sync                    # runtime + dev tools (pytest, manifold3d, matplotlib)
uv sync --extra open3d     # optional: Open3D as a fallback ray caster
uv sync --extra viz        # optional: plotly, for the viewer (neuromesh-view)
```

Python 3.12+. Runtime dependencies are numpy, scipy, trimesh, scikit-learn, PyMaxflow, embreex (Embree ray casting)
and mapbox-earcut, all installed from wheels.

## Command line

```sh
uv run neuromesh-partition --input cell.obj --output-dir out/            # plane cuts (default)
uv run neuromesh-partition --input cell.obj --output-dir out/ --cut-mode edge
uv run neuromesh-partition --input raw.obj --output-dir out/ --repair    # open / non-manifold input
uv run neuromesh-partition --input cell.obj --output-dir out/ --points synapses.csv   # labelled points decide the parts
```

The flags keep the C++ names and defaults (`--rays`, `--cone-angle`, `--no-postprocess`, `--clusters`, `--lambda`,
`--min-faces`, `--min-spine-faces`, `--bridge-max-faces`, `--spine-sdf-percentile`, `--max-passes`, `--soma-id`,
`--allow-open`). `--sdf-file` / `--seg-file` read the C++ sidecar formats, so you can reuse SDF values or a
segmentation from either implementation. `--write-sdf` saves ours. Run `neuromesh-partition --help` for the rest.
The exit code is 0 when every check passes, 1 if a check fails, and 2 for unusable input (including a missing or
unreadable file).

## Python

```python
from neuromesh.partition import load_mesh, partition_mesh

mesh, report = load_mesh("cell.obj", repair=False)
result = partition_mesh(mesh, cut_mode="plane")
print(result.checks.summary())
result.save("out/")
```

## Outputs

| File | Contents |
|---|---|
| `parts/part_NNN_<label>.obj` | one closed, watertight mesh per part; part 0 is the soma |
| `parts.json` | per part: id, label, `section` (with `--points`: the annotated section such as `"spine TS28"`, else null), file, surface face count, volume, area, mean SDF, its caps (junction, first face, face count); `neck_moved` on a spine whose base went to its parent (D-30); `input_volume` |
| `junctions.json` | one record per cut (below) |
| `segment.seg` | part id per input face (C++ `.seg` sidecar format); see below for faces a plane cut splits |
| `points.json` | with `--points` only: one record per point, including its position in mesh units (see [Point guidance](#point-guidance-d-21)) |
| `face_sdf.npz` | the thickness (SDF) of every surface face of every part, parts in `parts.json` order; the viewer uses it |
| `partition_log.txt` | parameters, counts, merges by rule, handle cases, spine merges (`spine_merges`: chunks joined, spines under the size threshold), fallbacks, timings, check results, mixed-part warnings |

**Split faces in `segment.seg`.** A plane cut splits the input triangles it crosses, so one input face can lie in
two parts. Such a face goes to the part holding most of its area (ties: the lower part id). If that leaves a part
with no face at all (it is made only of pieces of split faces, e.g. a short spine cut flat), the part takes the
input face where it holds the largest share, from a part that keeps at least one face. So every part has at least
one face in the file.

Junction record:

| Field | Meaning |
|---|---|
| `id` | junction id |
| `parts` | `[parent, child]`; the parent is nearer the soma |
| `kind` | `"attachment"` or `"contact"` (see below) |
| `point` | X: area centroid of the cap |
| `normal` | unit cap normal, pointing from parent into child |
| `area`, `equivalent_radius`, `perimeter` | cap area, `sqrt(area/π)`, loop length |
| `mode` | `"plane"` or `"edge"` (the mode actually used for this junction) |
| `planarity_rms` | RMS distance of the cap's loop from its best-fit plane (0 for plane cuts) |

### Attachments and contacts (D-9)

Real neuron meshes have tunnels (handles). In this cell they occur only in spines: a spine head or neck touching
its shaft a second time, typically a wrapping artifact. The soma and the dendrites themselves have none
(`cell_wrapped_simplified_1cc.obj` has genus 127; the soma part has genus 0). Where the partition leaves a tunnel
inside a dendrite part, that part holds spine tissue (see the `tunnel_in_non_spine` warning below). Between parts,
a tunnel means two parts share more than one boundary loop, or the part graph has a cycle. The partition handles this without
merging a spine into its neighbour:

- **Attachment junctions form a tree rooted at the soma (R7).** Every part except the soma has exactly one: its
  connection toward the soma.
- **A spine's parent is the neighbour it shares the most boundary with** (summed loop lengths), and its
  attachment is the loop to that neighbour with the **smallest cap area**: its neck. Ties go to the lowest median
  SDF of the spine faces on the loop. (For a one-piece spine this is the neck. Once D-15 joins a thick foot, neck
  and head into one part, the neck is inside the part and the foot's base is the widest contact, so a head that
  merely touches another dendrite does not become the attachment.)
- **Every other shared loop is a `contact` junction.** It has the same identical, oppositely oriented cap on both
  parts and the full record, but is not part of the tree. `partition_log.txt` and `CheckReport.contacts` give
  the count.
- **Spines are never merged into the soma or a dendrite because of a handle.** Spine-labelled pieces of one spine
  split across a handle are merged into one spine (and so are all touching spine pieces, D-15).
- **A handle or cycle through soma/dendrite parts only** is logged under `handle_cases` with the part ids and
  location. Since tunnels occur only in spines, a spine-sized part on it (at most `--spine-max-area-fraction` of
  the surface), typically a thick spine head or a stubby spine that the thinness rule called dendrite, is
  relabelled **spine**. The handle then becomes that spine's attachment plus a contact. Otherwise, two dendrite
  pieces are merged. Nothing is ever merged into the soma: a soma–dendrite double loop stays a contact. A thin
  "spine" that is the only link to a dendrite piece is relabelled dendrite.

### Labels

Spines only touch a dendrite or the soma, never another spine (D-15). The default label rule (`--label-rule
structure`) follows from that and from the cell's shape. It does not use thickness, because next to the soma a
spine's base reads as thick as the soma:

- **soma**: the segment with the largest area × median SDF (`--soma-rule faces` gives the C++ largest face count).
- **dendrite**: a *process*, i.e. a part too big or too long to be a spine: more than `--spine-max-area-fraction`
  (default 2.5%) of the cell's surface, or longer than `--spine-max-length` soma radii (default 1.5; length is the
  extent along the principal axis, the soma radius is sqrt(soma area / 4π); 0 turns the limit off). Every part on
  the **widest path** from the soma to a process is dendrite too, so a dendrite may come out as a chain of pieces
  (D-8). The widest path maximizes the narrowest shared boundary (in mesh edges) along the way (ties: fewer parts),
  so a dendrite's trunk wins over a spine whose narrow neck happens to touch both the soma and the trunk.
  Dendrites cut at the field-of-view edge are processes by size. The soma radius comes from the soma part's own
  surface, so on a cell whose soma is split into many small pieces the length limit gets shorter; set
  `--spine-max-length` if needed.
- **spine**: every other part. Each connected group of such parts is one protrusion off the soma or a dendrite and
  becomes **one spine part** (`spine_chunks_merged` in the log, with location): a thick base chunk, a neck and a
  head segmented apart are joined. If a group as a whole is bigger or longer than the limits above, it is dendrite
  instead (e.g. a thin side branch reaching the field-of-view edge).
- **A spine starts at its neck (D-30, on by default).** D-15 joins a spine's thick base to its neck and head. When
  that base is really a wide, flat plate lying on the soma or dendrite (a sheet of surface, sometimes with a bump),
  the plate belongs to the parent. For each spine the partition walks out over its surface from where it meets
  its parent and measures the ring round the spine at each walking distance. The **neck** is the shortest ring
  between the base and the spine's points (with `--points`; otherwise its far end) beyond which the spine widens
  to at least twice the neck, so a tapering tip is not a neck. When the neck ring is at most
  `--spine-neck-ratio` of the base ring (default 0.25; 0 turns this off), everything on the base side of the neck
  joins the parent, bump included: the boundary moves to the base end of the neck (the first ring, walking out,
  within 1.5 times the neck ring). The spine keeps the piece beyond the neck that holds its points or far end. No
  new part is made. Logged as `neck_moved` (under `neck_moves`, with the spine, `ratio`, `share_moved` of its
  surface, `height` and location), and the spine's `parts.json` record gets `"neck_moved": {"ratio", "share_moved"}`.
  **Only a flat base moves (D-33).** Its `height` is the median distance of its faces from the plane fitted to the
  loop where it meets its parent, in units of the base ring's radius. A flat plate scores about 0 however wide it
  is, and the median ignores a bump on it. Above 0.25 the base is a foot, not a plate, and stays with its spine:
  a cylindrical foot of radius 2 scores 0.11, 0.31, 0.44 and 0.54 at heights 0.3, 0.6, 0.9 and 1.2, so only the
  first moves. TS58 scores 0.17.
  The base also stays, logged as `neck_kept` with the reason, when moving it would raise the tunnel count of the
  parent's surface (D-9; a tunnel the parent's count already includes is not caught), when the spine's points lie
  in more than one piece beyond the neck, or when a piece beyond the neck without the spine's points is big
  enough to be a spine itself. A labelled point on the base keeps the whole base, because the neck is only
  searched for before the nearest point. On `cell_wrapped_simplified_1cc.obj` with points it changes only spine
  TS58 (ratio 0.07); the next closest spines measure 0.45 and 0.5. The rule runs after the D-15 joins and before
  D-16, so a trimmed spine is then judged by its new size. It runs in one clean-up pass only: the shape pass
  without `--points`, the points-guided pass with them (the shape pass then leaves every spine whole, so a spine
  without points is seeded with its full shape). It is off in the rebuild after the D-34 tunnel moves, whose
  labels already hold every neck move.
- **Spine size threshold (D-16).** A spine smaller than `--spine-min-area-fraction` of the surface (default
  0.0002 = 0.02%) joins the soma or dendrite it attaches to (its parent, as above). Each
  merge is logged as `spine_below_min_area` with its location. 0 turns this off.
  A small spine with a tunnel is kept, so the tunnel stays inside a spine (D-9): one with more than one boundary
  loop (a tunnel or a contact), a handle spine, or one whose own surface has a handle. Each is logged once as
  `spine_below_min_area_kept` with the reason.
- **Field-of-view end caps (D-20, off by default).** A dendrite cut off where the imaging data ends has a flat,
  non-physical cap, and the SDF along the cap's rim is often low enough that a piece of the rim is labelled spine.
  `--fov-box auto` (the mesh bounding box) or `--fov-box x0,y0,z0,x1,y1,z1` turns on a fix: a spine that reaches
  the box (within `--fov-margin`, default 1% of the box's largest side) and has **no neck** joins the part it
  attaches to, logged as `fov_cap_merged` with its location and the measured ratio (`opening`). No neck means its
  opening onto its parent (taken as a circle as long as that loop, since the loop bends around the cap's rim) is
  at least half its own surface: no deeper than a hemisphere, a lid rather than a protrusion. Most spines have a
  narrow neck and stay far below that, also when the box cuts their head. But short, wide (stubby) spines can pass
  too (about 5% of the spines on `cell_wrapped_simplified_1cc.obj`, none of them near its box), and the loop length
  runs high on the jagged, stair-step loops of a real mesh (ratios above 1 occur). So the option assumes that no
  stubby spine touches the box; check the `opening` values of the merges. Spines with a tunnel are kept as in D-16
  (`fov_cap_kept`, also with `opening`), and `no_tunnel_moved` covers these merges too. A box given by hand must
  hold the mesh (within the margin), with each lower corner below the upper one; otherwise the run stops with an
  error.
- **Tunnels go into spines (D-34, on by default; `--no-tunnels-to-spines` turns it off).** Tunnels belong in
  spines only, so after the parts are built (and guided by the points), every tunnel left in a soma or dendrite
  part is handed to a spine, one at a time. Patches are grown over the part's surface (shortest path between face
  centres) from each junction loop between the part and a spine, and from faces inside each ball of the surface
  that holds a tunnel (as the viewer's `--holes` finds them). From each start, the patch grows to the smallest size
  at which handing it away takes exactly one tunnel out of the part and leaves the part one piece, judged with the
  boundary as it will be cut and with any smaller piece it cuts off going along. A patch never takes more than half
  the part. The smallest patch over all starts wins. If it touches a spine part, it joins that spine (the one it
  shares the most edges with); otherwise it becomes a new spine part, numbered after the others and named
  `spine H<n>` (H for hole) in `parts.json`'s `section`, with `has_points` false in `--points` runs. A new spine
  must close into a positive volume with the caps the output may use. A patch holding a used point (D-21) of a
  section other than its new part's is never taken; when every patch that removes a tunnel holds one, the tunnel
  stays, with that reason. The part graph is then rebuilt with the old part ids. A move is undone if the
  soma/dendrite tunnels do not drop by exactly one per move, the patch does not end up in a spine, or a face away
  from the patch changes part (all moves are tried together first, then one at a time if that fails). In plane
  mode the junction loops a moved patch touches keep their edge boundary, because a plane could hand the tunnel
  back. The log has `tunnels_to_spines` with one line per tunnel in a soma/dendrite part (moved: how many faces,
  into which spine or new spine; left: why). A spine that took patches has `tunnels_from` in `parts.json`.
- The check `spines_separate` fails if any junction (attachment or contact) joins two spine parts, and
  `no_tunnel_moved` fails if the D-16, D-20 or D-30 moves raised the genus of a soma or dendrite part's surface. It compares
  each part before and after the merges, rather than requiring genus 0, because the dendrite parts can already
  hold tunnels: on `cell_wrapped_simplified_1cc.obj` they carry 15 in six parts (genus 1, 1, 2, 3, 3 and 5; the soma has none),
  mostly thin and at spine feet. That is spine tissue left inside dendrites, reported as a `tunnel_in_non_spine`
  warning (below), not tolerated as normal input. Genus is counted on the part's surface, with pinched vertices
  (two face fans meeting at one point) split so that a pinch doesn't count as a tunnel.
- `too_long_for_spine` in the log counts the parts and spine groups that the length limit alone made dendrite.

`--label-rule sdf --spine-min-area-fraction 0` restores the rule of PR #1: a spine is thin (median SDF below the `--spine-sdf-percentile` of
part medians), small, at least `--min-spine-faces` faces and short. That rule calls thick spine bases on the soma
dendrite, and its "only link to a dendrite piece" fix then turns their thin necks into dendrite too.

On `cell_wrapped_simplified_1cc.obj` the person's part labels (a hint, not ground truth: D-17) agree with the
structure rule on 96 of 113 labelled parts (85%; PR #1's rule: 80, 71%). See the PR for the confusion matrix and
the disagreements.

**Mixed-part warnings (D-13).** Without labelled ground truth a mixed part can't be ruled out, so the result lists
suspicious parts as warnings (`CheckReport.warnings`, `mixed_part_warnings` in the log). They are never check
failures and change nothing. Signals: a dendrite with a thin region (≥ 10% of its area, ≥ 4× thinner in SDF than
the rest: a spine absorbed?), a spine with ≥ 25% of its area as thick as 0.75× its parent's median SDF, a spine
without a thin neck that reaches the mesh bounding box (a cut-off dendrite end?), and in plane mode a part whose
volume moved more than 15% against edge mode, and a soma or dendrite part with a tunnel (`tunnel_in_non_spine`,
with the count; tunnels occur only in spines, so it most likely holds spine tissue). `partition_log.txt` gives
the total as `tunnels_in_non_spine`, a target for later work to bring to 0. See `neuromesh/partition/mixed.py`.

The defaults lean toward more, anatomically pure parts (D-8): one dendrite may come out as a chain of several
dendrite parts, but a part never mixes soma, dendrite and spine surface. Small thick leaves on the soma are not
merged into it (D-10; `--leaf-stub-into-soma` restores the C++ behaviour). The exceptions are spines under the
D-16 size threshold (above) and a **dent**: a leaf
part whose closed volume is not positive, i.e. a flat or concave patch rather than a protrusion. It can't be a
compartment (R3 needs a positive volume), so it joins its only neighbour, the soma included, and the log lists
it under `handle_cases` as `dent_merged`. `--keep-dents` turns this off.

### Point guidance (D-21)

`--points FILE.csv` takes labelled points, such as synapse active zones, and makes the parts follow them. Each
point names its section in `object_name`: `soma`, `Dendrite N` or `TS N` (a thorny spine), with annotator notes
such as `(V)` or `- maybe` ignored. The coordinates are `x_px`, `y_px` and `z_slice`, in the mesh's pixel units:
mesh z = slice × `--points-z-scale` (default 13.917, the slice spacing over the 5.03 nm pixel size).

1. **Snap.** Each point's nearest spot on the surface is found exactly. A point farther than
   `--points-max-distance` (default 50 pixels, about 250 nm) is an outlier and ignored. The face under each other
   point is a *seed* of its section.
2. **Spread the labels (random walker).** Every face gets the section whose seeds a random walk from it would
   most likely reach first (Grady 2006; equivalently harmonic label propagation, Zhu, Ghahramani & Lafferty 2003).
   Steps across concave creases (`--points-beta`, default 10) and across jumps in thickness (log SDF,
   `--points-gamma`, default 2) are hard to take, so the borders settle on necks and narrowings. It is one sparse
   linear solve, a few seconds on a 330,000-face cell. Seeds are fixed, so every point keeps its section.
   Spines that hold no point come from the shape-based partition and get their own labels, so a neighbouring
   section does not swallow them.
3. **One piece per section where possible.** A point that leaves its section in two pieces but lies within
   `--points-tie-distance` (default half a slice, about 7 pixels) of the section's main piece seeds that piece
   instead: it sits between two surfaces and its z is only known to half a slice. A point farther from its main
   piece keeps its own piece, so the section gets several parts, all named after it.
4. **Locked through the cleanup.** The usual boundary regularization runs, but seed faces never change part, two
   different sections are never merged, an annotated part takes its section's kind (soma, dendrite or spine), and
   **two annotated spines may touch** (a contact or attachment between them, with the usual shared cap; a spine
   that touches only spines attaches to one). A plane cut that would move a point's spot to the other part is
   rejected and that junction keeps its edge cut.
5. **Check.** `points_agree` fails if a point within the distance limit does not lie on a part of its own section
   (its nearest spot, or within the tie distance of it). Some points can't be honoured, and are *unresolved*
   instead: a warning with the reason, not a failure.
   - Its nearest mesh triangle already holds a point of another section. The mesh's triangles (median edge about
     38 pixels on `cell_wrapped_simplified_1cc.obj`) are larger than the spacing of some points, and a triangle
     belongs to one part. The section with more points keeps the triangle.
   - It would make a piece of its section under `--min-faces` faces apart from the rest: too small to be a part.

**Spines with no points.** A spine part that holds no point that guided the partition (points too far from the
surface, and unresolved points, do not count) stays a spine: it may be a real spine nobody annotated. So that it is
easy to tell apart when building a model, it is named `spine NP1`, `spine NP2`, ... in `parts.json`'s `section`
(NP = no points, numbered by part id), and every part gets `has_points` (true or false). Both appear only in runs
with `--points`. The log line `point_spines_without_points` gives the count. A section whose points were all too
far from the surface gets no part; `point_sections_all_too_far` names each one and the part most of its points are
nearest to (for example `spine TS5: all 15 points too far from the surface; 8 nearest spine NP7`), which may be
that section's structure. In the viewer the NP names show in grey, and "Mark spines with no points" colours those
spines pink.

`points.json` lists every point: its CSV row, section, distance to the surface (also in nm), whether it was used,
the part it lies on and that part's section, whether it agrees, and why it is unresolved. The log adds counts,
outliers by section, the points re-seeded under the tie rule, sections with several parts, and every
unresolved point. `--points-cv K` also reports how well each fold of hidden points is predicted from the others
(K-fold cross-validation).

On `cell_wrapped_simplified_1cc.obj` with `Cell_All_AZ_synapse_points.csv` (1,140 points, 84 sections), 18 points
are outliers (all of TS 5, which the mesh seems to lack, two of TS 13 and one of TS 18). 1,096 of the other 1,122 lie on
their own section's part, all checks pass, and the 26 unresolved points are almost all in four pairs of sections
whose points overlap on one structure: TS 13 and TS 52, TS 24 and TS 68, TS 20 and TS 69, TS 14 and TS 30 (and
TS 48 and TS 71 share a structure too). These look like one thorny excrescence annotated twice; see
`point_unresolved` in the log.

## Viewing results

`neuromesh-view` turns a results folder into one web page you can open in any browser, with no server and no
internet connection needed (everything, including the plotting library, is inside the file). It needs the `viz`
extra (`uv sync --extra viz`, or `pip install "neuromesh[viz]"`).

```sh
uv run neuromesh-view out/                     # writes out/viewer.html
uv run neuromesh-view out/ -o cell.html --open # pick the file name and open it when done
uv run neuromesh-view out/ --holes             # also find and mark holes inside the soma and dendrites
```

What the page shows and lets you do:

- **The cell in 3D**, each part coloured by its label: grey soma, blue dendrites, orange spines. Drag to turn it,
  scroll to zoom. When the page opens no label is picked, so clicking a part only shows its details and never
  changes its label.
- **Relabel parts.** Pick a label with the buttons or the keys 1 to 4 (the fourth, purple, is "unsure"), then click
  parts to give them that label. Click the picked button again (or press its key again, or Esc) to stop labelling
  and go back to only moving the camera; the line under the buttons says which label, if any, is picked. Z undoes, "Reset all" goes back to the program's labels. Changed parts are drawn
  brighter and listed under "Changed". Your labels stay in the browser if you close the tab; "Download labels"
  saves them as a JSON file to hand back, and "Load labels" reads such a file again.
- **Details of a part** when you hover over it: its size, thickness, the part it hangs off and the parts hanging
  off it, its annotated section (with `--points` runs) and how many annotated points landed on it.
- **Thickness.** "Colour by thickness (SDF)" colours every triangle by how thick the cell is there. Below the 3D view,
  one chart shows how many triangles have each thickness, split by label, with the thresholds the program used; the
  other plots each part's typical thickness against its size (click a dot to find the part). The table of small
  "dendrite" parts lists the ones most likely to be mislabelled.
- **Junctions**: the points where parts were cut apart (hidden at first; click their entry in the legend).
- **Annotated points** (runs made with `--points`): every point, green if it landed on a part of its own section,
  red if on another section's part, amber if it could not be honoured ("unresolved"), grey if it was too far from
  the surface to be used. Hover over a point for its section and status. "Section names" writes each part's
  section (such as TS28, or D3 for dendrite 3) on the cell. Leave the points out with `--no-points`.
- **Holes** (with `--holes`): spots where a soma or dendrite part has a tunnel through it, marked by red rings named
  T1, T2 and so on. Real tunnels only occur in spines, so each one usually means some spine tissue ended up inside
  that part. Finding them takes a few seconds to a minute on a full cell.

Folders written before `face_sdf.npz` existed still open; the page then leaves out the thickness colours and the
thickness chart. The page for `cell_wrapped_simplified_1cc.obj` (111 parts, about 330,000 triangles) is about 14 MB.

From Python: `neuromesh.viz.build_viewer(results_dir, out_html=None, *, title=None, holes=False, points=True)`;
`neuromesh.viz.tunnel_spots(results_dir)` returns the holes on their own.

## How it works

1. **Input checks (R1).** The mesh must be closed, edge-manifold, consistently wound and one edge-connected piece.
   Inside-out meshes are flipped. `--repair` / `--keep-largest` fix common problems. Otherwise you get a clear
   error.
2. **SDF.** The shape-diameter function per face, ported from CGAL: 25 rays in a 120° cone, robust weighted
   average, missing-value fill and bilateral smoothing, normalized to [0, 1]. Rays use Embree (Open3D fallback).
3. **Segmentation.** Log-normalized SDF, a 3-cluster Gaussian mixture, then an alpha-expansion graph cut
   (PyMaxflow) with CGAL's dihedral-angle smoothness term.
4. **Merge.** A port of the C++ `segment_merge` rules (artifacts, bridges, leaf stubs; spines kept), followed by
   boundary regularization: tooth smoothing, pinch and triple-junction fixes, and the D-9 handle rules above. The
   result is that every shared boundary is a set of simple loops between exactly two parts.
5. **Cuts.**
   - **plane** (default): for each junction, fit a plane to the boundary loop, slide it along its normal if needed
     (up to 1.5 loop radii into the child), trace its cross-section near the loop and move the boundary onto that
     flat curve, splitting the triangles it crosses. The surface itself does not change.
   - Each offset is rejected, and the next tried, if the cross-section is not one simple closed curve that
     separates parent from child, would reach a third part or another loop, would make a part's volume
     non-positive, **would move either part's volume more than 25% from its edge-mode volume**, or **would give a
     flat cap under 1/4 of the smallest cross-section found at an earlier offset** (both mean the plane slid past a
     neck toward a tip). The reference is not the old edge loop: on a flared spine foot that loop can be about 5×
     the neck's section, and the neck is where the cut belongs.
     After the last offset the junction falls back to **edge** mode, with the reasons in `fallback_reason`.
   - Crossing points that land within 1e-3 mean edge of a vertex snap onto it, and the new boundary is traced
     before anything changes: it must be exactly the flat loop, one simple cycle.
   - **edge**: the cap is the triangulated boundary loop as it is.
   - In both modes each loop is triangulated once (earcut on the loop's plane, or a centroid fan if the
     projection is not simple). The parent gets the triangles facing into the child, and the child gets them
     reversed.
6. **Checks (R3–R7)** run on every result and on saved files (`check_output_dir`):
   - R3: every part is watertight, winding-consistent and one piece, also after welding vertices with identical
     coordinates (what most mesh readers do), so a loop that touches itself fails.
   - R4: each cap is identical in both parts, faces opposite ways, and its boundary is one simple loop when welded.
   - R5: the junction records are complete.
   - R6: the part volumes sum to the input volume within 0.5%. Shared caps cancel, so in practice the error is
     about 1e-16.
   - R7: the attachments form a tree rooted at the soma, and each one's first part is the one nearer the soma.
   - D-15 (`spines_separate`): no junction joins two spine parts (`check_output_dir` reads the labels from
     `parts.json`), unless both carry an annotated section (D-21).
   - D-21 (`points_agree`, with `--points`): every point within the distance limit lies on its section's part,
     except the unresolved ones (warnings).
   - D-16 (`no_tunnel_moved`): small-spine (and D-20 field-of-view cap) merges added no tunnel to a soma or dendrite part. This one runs on the
     result only: saved files don't record merges.

## Tests

```sh
uv run pytest                  # synthetic neuron (manifold3d), both cut modes, handle spine, CLI, I/O, geometry
uv run pytest -m "not slow"    # skip the C++ parity test
```

The parity test compares with the C++ outputs in `$NEUROMESH_CGAL_OUTPUT`, by default
`../neuromesh-cgal/data/output` next to this repository, and skips itself when that folder is missing.

`neuromesh.partition.synthetic.make_synthetic_neuron()` builds a neuron with known anatomy (soma, two dendrites,
spines with necks, optional handle spines) for tests and demos. Variants of it (a spine 0.3 from the soma, two spines with touching heads) are tests of the
plane-cut limits and the mixed-part warnings.
