"""A synthetic neuron with known anatomy, for tests and demos (needs manifold3d).

Soma: sphere at the origin.  Dendrites: two cylinders along +x and -x.
Spines: a thin neck cylinder topped by a spherical head, standing on a
dendrite.  ``SyntheticNeuron.spines`` records each neck's base and axis.
``handle_spines`` adds spines with a second neck from the dendrite to the same
head: a tunnel (handle) through a spine, the shape behind D-9's contacts.  With
``handle_bridge`` a bar joins a handle spine's two necks just above the dendrite: a
spine whose ring-shaped base a too-high cut leaves in the dendrite (D-29).
``soma_spines`` stand on the soma on a wide cylindrical foot (the thick base
that segmentation can cut off as its own piece, D-15), and ``stubs`` are short
dendrite branches from the soma, each with a spine on its tip.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import trimesh


@dataclass
class SpineSpec:
    base: np.ndarray  # neck centre where it leaves the dendrite surface
    axis: np.ndarray  # unit, outward
    neck_length: float
    neck_radius: float
    head_radius: float
    second_base: np.ndarray | None = None  # base of the second neck (handle spines)
    foot_radius: float = 0.0  # soma spines: radius of the cylindrical foot under the neck
    foot_height: float = 0.0  # soma spines: foot height above the soma surface (base is on the soma)

    @property
    def neck_top(self) -> np.ndarray:
        return self.base + self.axis * self.neck_length


@dataclass
class SyntheticNeuron:
    mesh: trimesh.Trimesh
    soma_radius: float
    dendrite_radius: float
    dendrite_length: float
    spines: list[SpineSpec] = field(default_factory=list)
    stubs: list[tuple[np.ndarray, float, float]] = field(default_factory=list)  # (unit axis, radius, length)


def make_synthetic_neuron(
    soma_radius: float = 5.0,
    dendrite_radius: float = 1.0,
    dendrite_length: float = 22.0,
    neck_radius: float = 0.2,
    neck_length: float = 1.4,
    head_radius: float = 0.55,
    spine_positions: tuple[tuple[int, float, float], ...] = ((+1, 11.0, 0.0), (+1, 17.0, 90.0), (-1, 14.0, 200.0)),
    edge_length: float = 0.25,
    handle_spines: tuple[tuple[int, float, float], ...] = (),
    soma_spines: tuple[tuple[float, float, float, float], ...] = (),
    stubs: tuple[tuple[float, float, float, float], ...] = (),
    handle_bridge: float | tuple[float, ...] = 0.0,
    handle_bridge_radius: float | None = None,
) -> SyntheticNeuron:
    """Build the neuron.  ``spine_positions`` are (side, distance from soma centre, angle in degrees).

    ``soma_spines`` are (polar angle, azimuth in degrees, foot radius, foot height): a spine on
    the soma whose neck rises from a cylindrical foot.  ``stubs`` are (polar angle, azimuth,
    radius, length): a dendrite branch from the soma ending in a hemisphere, with a spine
    (same neck and head as the others) standing on its tip.  ``handle_bridge`` > 0: a bar (radius
``handle_bridge_radius``, default the neck's) joins each handle spine's two necks at that height
above the dendrite surface (several heights: one bar each)."""
    from manifold3d import Manifold

    seg_big = 96
    seg_small = 24
    body = Manifold.sphere(soma_radius, seg_big)
    for side in (+1, -1):
        cyl = Manifold.cylinder(dendrite_length + soma_radius * 0.5, dendrite_radius, dendrite_radius, 48)
        # cylinder runs along +z from z=0: rotate onto +x / -x, starting inside the soma
        cyl = cyl.rotate([0.0, 90.0 * side, 0.0]).translate([side * soma_radius * 0.5, 0.0, 0.0])
        tip = Manifold.sphere(dendrite_radius, 48).translate([side * (soma_radius + dendrite_length), 0.0, 0.0])
        body = body + cyl + tip
    spines = []
    for k, (side, dist, ang) in enumerate(list(spine_positions) + list(handle_spines)):
        handle = k >= len(spine_positions)
        a = np.deg2rad(ang)
        axis = np.array([0.0, np.cos(a), np.sin(a)])
        base = np.array([side * dist, 0.0, 0.0]) + axis * dendrite_radius
        start = base - axis * dendrite_radius * 0.5  # bury the neck into the dendrite
        length = neck_length + dendrite_radius * 0.5 + head_radius * 0.5
        neck = Manifold.cylinder(length, neck_radius, neck_radius, seg_small)
        # rotate +z onto the spine axis
        rot = _rotation_to(np.array([0.0, 0.0, 1.0]), axis)
        neck = neck.transform(np.hstack([rot, start[:, None]]))
        head_c = base + axis * (neck_length + head_radius * 0.8)
        head = Manifold.sphere(head_radius, seg_small * 2).translate(head_c.tolist())
        body = body + neck + head
        second = None
        if handle:
            # second neck: from the dendrite 1.2 further along x, leaning into the head
            second = np.array([side * (dist + 1.2), 0.0, 0.0]) + axis * dendrite_radius
            start2 = second - axis * dendrite_radius * 0.5
            d = head_c - start2
            neck2 = Manifold.cylinder(float(np.linalg.norm(d)), neck_radius, neck_radius, seg_small)
            neck2 = neck2.transform(np.hstack([_rotation_to(np.array([0.0, 0.0, 1.0]), d), start2[:, None]]))
            body = body + neck2
            heights = handle_bridge if isinstance(handle_bridge, tuple) else (handle_bridge,)
            for h in (h for h in heights if h > 0):
                p1 = base + axis * h
                u = d / np.linalg.norm(d)
                p2 = start2 + u * ((p1 - start2) @ axis) / (u @ axis)  # second neck at the same height
                br = neck_radius if handle_bridge_radius is None else handle_bridge_radius
                bar = Manifold.cylinder(float(np.linalg.norm(p2 - p1)), br, br, seg_small)
                bar = bar.transform(np.hstack([_rotation_to(np.array([0.0, 0.0, 1.0]), p2 - p1), p1[:, None]]))
                body = body + bar
        spines.append(SpineSpec(base, axis, neck_length, neck_radius, head_radius, second))
    def add_spine(body, base, axis, extra=0.0):
        start = base - axis * (0.5 + extra)  # bury the neck in what it stands on
        length = neck_length + 0.5 + extra + head_radius * 0.5
        neck = Manifold.cylinder(length, neck_radius, neck_radius, seg_small)
        neck = neck.transform(np.hstack([_rotation_to(np.array([0.0, 0.0, 1.0]), axis), start[:, None]]))
        head = Manifold.sphere(head_radius, seg_small * 2).translate(
            (base + axis * (neck_length + head_radius * 0.8)).tolist())
        return body + neck + head

    for theta, phi, foot_r, foot_h in soma_spines:
        axis = _direction(theta, phi)
        surface = axis * soma_radius
        foot = Manifold.cylinder(foot_h + 0.5, foot_r, foot_r, seg_small * 2)
        foot = foot.transform(np.hstack([_rotation_to(np.array([0.0, 0.0, 1.0]), axis),
                                         (surface - axis * 0.5)[:, None]]))
        body = add_spine(body + foot, surface + axis * foot_h, axis)
        spines.append(SpineSpec(surface + axis * foot_h, axis, neck_length, neck_radius, head_radius,
                                foot_radius=foot_r, foot_height=foot_h))
    stub_list = []
    for theta, phi, r, length in stubs:
        axis = _direction(theta, phi)
        start = axis * soma_radius * 0.5
        cyl = Manifold.cylinder(length + soma_radius * 0.5, r, r, 48)
        cyl = cyl.transform(np.hstack([_rotation_to(np.array([0.0, 0.0, 1.0]), axis), start[:, None]]))
        tip_c = axis * (soma_radius + length)
        body = body + cyl + Manifold.sphere(r, 48).translate(tip_c.tolist())
        base = tip_c + axis * r
        body = add_spine(body, base, axis)
        spines.append(SpineSpec(base, axis, neck_length, neck_radius, head_radius))
        stub_list.append((axis, r, length))
    body = body.refine_to_length(edge_length)
    m = body.to_mesh()
    mesh = trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts), process=True)
    return SyntheticNeuron(mesh, soma_radius, dendrite_radius, dendrite_length, spines, stub_list)


def _direction(theta_deg: float, phi_deg: float) -> np.ndarray:
    t, p = np.deg2rad(theta_deg), np.deg2rad(phi_deg)
    return np.array([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)])


def _rotation_to(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if np.isclose(c, -1.0):
        return -np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1.0 + c)
