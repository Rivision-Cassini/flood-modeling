"""Model 1: bathtub model with connectivity (fast, final state only)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def bathtub(z, river, stage, connected=True):
    """Bathtub model relative to the river (HAND principle).

    Water surface of each cell = river-bed elevation of the nearest river cell + stage.
    This makes it work in sloping valleys too. With connected=True only areas
    connected to the river through wet cells are flooded.
    Returns the water depth d = max(0, wse - z).
    """
    valid = np.isfinite(z)
    _, (ii, jj) = ndimage.distance_transform_edt(~river, return_indices=True)
    wse = z[ii, jj] + stage
    wet = valid & (z < wse)
    if connected:
        lab, _ = ndimage.label(wet)  # 4-neighbourhood, like the 2D model
        keep = np.unique(lab[river & wet])
        wet = np.isin(lab, keep[keep > 0])
    return np.where(wet, wse - z, 0.0)
