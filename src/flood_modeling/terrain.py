"""Prepare terrain for a real region: put a river course (a line in flow direction, e.g. from
OpenStreetMap via the data package) into the raster and burn in the river bed.

Why: elevation models such as Copernicus GLO-30 show the water surface, riverside trees or
bridges along the river. Left as is, water backs up artificially at such spots. So the river
bed gets a longitudinal profile that never rises downstream, and is lowered by channel_depth.
"""
from __future__ import annotations

import numpy as np


def chain_lines(lines):
    """Join pieces (each in flow direction) into one continuous line."""
    lines = [np.asarray(l, float) for l in lines]
    key = lambda p: (round(p[0], 7), round(p[1], 7))  # noqa: E731
    starts = {key(l[0]): i for i, l in enumerate(lines)}
    ends = {key(l[-1]) for l in lines}
    first = [i for i, l in enumerate(lines) if key(l[0]) not in ends]
    if len(first) != 1:
        raise ValueError(f"River course is not uniquely connected ({len(first)} start points)")
    out, i, seen = [lines[first[0]]], first[0], {first[0]}
    while key(lines[i][-1]) in starts:
        i = starts[key(lines[i][-1])]
        if i in seen:
            break
        seen.add(i)
        out.append(lines[i][1:])
    return np.concatenate(out)


def river_path(line_lonlat, transform, crs, shape, step=None):
    """Line (lon, lat) -> ordered sequence of cells (row, col) in the raster, 4-connected
    (the model lets water flow only across edges, not across corners)."""
    from rasterio.transform import rowcol
    from rasterio.warp import transform as warp

    xs, ys = warp("EPSG:4326", crs, line_lonlat[:, 0].tolist(), line_lonlat[:, 1].tolist())
    xs, ys = np.array(xs), np.array(ys)
    dx = abs(transform.a)
    step = step or dx / 4
    seg = np.hypot(np.diff(xs), np.diff(ys))
    s = np.concatenate([[0], np.cumsum(seg)])
    t = np.arange(0, s[-1], step)
    px, py = np.interp(t, s, xs), np.interp(t, s, ys)
    r, c = rowcol(transform, px, py)
    r, c = np.asarray(r), np.asarray(c)
    ny, nx = shape
    path = []
    for ri, ci in zip(r, c):
        if not (0 <= ri < ny and 0 <= ci < nx):
            if path and path[-1] is not None:
                path.append(None)                       # line leaves the raster
            continue
        cell = (int(ri), int(ci))
        if path and path[-1] == cell:
            continue
        if path and path[-1] is not None:
            pr, pc = path[-1]
            if abs(pr - cell[0]) + abs(pc - cell[1]) == 2:  # diagonal: insert an intermediate cell
                path.append((pr, cell[1]))
        path.append(cell)
    # longest connected piece inside the raster
    pieces, cur = [], []
    for p in path:
        if p is None:
            if cur:
                pieces.append(cur)
            cur = []
        else:
            cur.append(p)
    if cur:
        pieces.append(cur)
    if not pieces:
        raise ValueError("River course does not lie within the raster")
    return max(pieces, key=len)


def burn_river(z, path, channel_depth=2.0, window=2):
    """Burn the river bed in along path (flow direction).
    Longitudinal profile: lowest value in a window of ±window cells, then the running minimum
    downstream (never rising). Linearly interpolated between the points where a new minimum is
    reached (uniform slope instead of steps), minus channel_depth.
    So the bed never lies above the elevation model. River cells without elevation (NoData, e.g. the empty corners
    of a rotated DEM where the river crosses the border) get the bed, so the channel stays open through them.
    Returns (z_new, river_mask, bed)."""
    z = np.array(z, float)
    rr = np.array([p[0] for p in path])
    cc = np.array([p[1] for p in path])
    zp = z[rr, cc]
    ok = np.isfinite(zp)
    if not ok.any():
        raise ValueError("the river course lies entirely in NoData cells of the DEM")
    k = np.arange(len(zp))
    zp = np.interp(k, k[ok], zp[ok])                          # gaps: neighbours along the river
    local = np.array([zp[max(0, i - window): i + window + 1].min() for i in range(len(zp))])
    cm = np.minimum.accumulate(local)
    i = np.arange(len(cm))
    anchors = np.flatnonzero(np.r_[True, cm[1:] < cm[:-1]])
    anchors = np.unique(np.r_[anchors, len(cm) - 1])
    bed = np.interp(i, anchors, cm[anchors]) - channel_depth
    z[rr, cc] = np.fmin(z[rr, cc], bed)                      # fmin: NoData (NaN) cells take the bed
    mask = np.zeros(z.shape, bool)
    mask[rr, cc] = True
    return z, mask, bed


def boundary_side(cell, shape):
    """Which boundary a cell lies on ('N','S','W','E'), or None."""
    r, c = cell
    ny, nx = shape
    if r == 0:
        return "N"
    if r == ny - 1:
        return "S"
    if c == 0:
        return "W"
    if c == nx - 1:
        return "E"
    return None
