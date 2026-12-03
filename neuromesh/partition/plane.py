"""Plane cuts (filled in after the edge-cut milestone)."""

from __future__ import annotations

import numpy as np


def plane_cut(state, parent: int, child: int, band: float = 2.0):
    """Move the parent/child boundary onto a plane. Returns (ok, reason, normal)."""
    return False, "plane cut not implemented yet", None
