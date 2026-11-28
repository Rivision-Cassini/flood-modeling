"""Shared constants and helper functions for all models."""
from __future__ import annotations

import numpy as np

G = 9.81
NODATA = -9999.0


def hydrograph(q_base, q_peak, t_peak_h, width_h):
    """Bell-shaped discharge wave Q(t) [m³/s], t in seconds."""
    def Q(t):
        return q_base + (q_peak - q_base) * np.exp(-(((t / 3600.0) - t_peak_h) / width_h) ** 2)
    return Q


def constant(q):
    return lambda t: q


def edge_cells(mask, side):
    """Cells of a mask that lie on a boundary ('N','S','W','E')."""
    m = np.zeros_like(mask, bool)
    sl = {"N": (0, slice(None)), "S": (-1, slice(None)),
          "W": (slice(None), 0), "E": (slice(None), -1)}[side]
    m[sl] = mask[sl]
    return m


def modify_terrain(z, mask, dz=None, level=None):
    """Scenario tool: raise/lower the terrain (sandbags, dike breach).
    dz: elevation change [m]; level: set an absolute elevation."""
    z2 = z.copy()
    if level is not None:
        z2[mask] = level
    if dz is not None:
        z2[mask] += dz
    return z2
