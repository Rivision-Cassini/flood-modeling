"""Flood extent as polygons: the area where the water is deeper than a threshold, as GeoJSON in WGS84.

Meant for maps and routing: e.g. "closed" areas for roads and evacuation (everything inside a polygon is under
water). Several thresholds give nested zones (e.g. 0.1 m flooded, 0.5 m impassable for cars).

    from flood_modeling.extent import extent_geojson
    fc = extent_geojson(result.max_depth, profile["transform"], profile["crs"], thresholds=[0.1, 0.5])
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _rdp(points, tol):
    """Ramer-Douglas-Peucker for an open polyline (n, 2): keep the points that deviate more than tol."""
    n = len(points)
    if n < 3:
        return points
    keep = np.zeros(n, bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = points[i], points[j]
        seg = points[i + 1:j]
        ab = b - a
        norm = np.hypot(*ab)
        if norm == 0:
            d = np.hypot(*(seg - a).T)
        else:
            d = np.abs(ab[0] * (seg[:, 1] - a[1]) - ab[1] * (seg[:, 0] - a[0])) / norm
        k = int(np.argmax(d))
        if d[k] > tol:
            keep[i + 1 + k] = True
            stack += [(i, i + 1 + k), (i + 1 + k, j)]
    return points[keep]


def _simplify_ring(ring, tol):
    """Simplify a closed ring (first point == last point); falls back to the original if it collapses."""
    pts = np.asarray(ring, float)
    if len(pts) <= 5 or tol <= 0:
        return pts
    m = int(np.argmax(np.hypot(*(pts - pts[0]).T)))
    out = np.vstack([_rdp(pts[:m + 1], tol)[:-1], _rdp(pts[m:], tol)])
    return out if len(out) >= 4 else pts


def _area(ring):
    x, y = np.asarray(ring, float).T
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def flood_polygons(depth, transform, crs, threshold=0.1, min_area_m2=None, simplify=True, properties=None):
    """Polygons (GeoJSON features in WGS84) around all cells with depth > threshold.
    min_area_m2: drop smaller patches (default: 2 cells). simplify: remove staircase points (tolerance dx/2).
    Holes (dry islands) are kept."""
    import rasterio.features
    from rasterio.warp import transform_geom

    d = np.nan_to_num(np.asarray(depth, float), nan=0.0)
    mask = d > threshold
    dx = abs(transform.a)
    min_area = 2 * dx * dx if min_area_m2 is None else float(min_area_m2)
    tol = dx / 2 if simplify else 0.0
    feats = []
    for geom, _ in rasterio.features.shapes(mask.astype(np.uint8), mask=mask, transform=transform, connectivity=4):
        rings = geom["coordinates"]
        area = _area(rings[0]) - sum(_area(h) for h in rings[1:])
        if area < min_area:
            continue
        rings = [_simplify_ring(r, tol).tolist() for r in rings if _area(r) >= min_area or r is rings[0]]
        g = transform_geom(crs, "EPSG:4326", dict(type="Polygon", coordinates=rings))
        g["coordinates"] = [[[round(x, 7), round(y, 7)] for x, y in r] for r in g["coordinates"]]
        feats.append(dict(type="Feature", geometry=g,
                          properties=dict(min_depth_m=threshold, area_km2=round(area / 1e6, 4), **(properties or {}))))
    return feats


def extent_geojson(depth, transform, crs, thresholds=(0.1,), min_area_m2=None, simplify=True, properties=None):
    """FeatureCollection with the flood extent for each threshold (deepest zones last, so they draw on top)."""
    feats = []
    for t in sorted(float(x) for x in thresholds):
        feats += flood_polygons(depth, transform, crs, t, min_area_m2, simplify, properties)
    dx = abs(transform.a)
    d = np.nan_to_num(np.asarray(depth, float), nan=0.0)
    summary = {f"area_km2_over_{t:g}m": round(float((d > t).sum() * dx * dx / 1e6), 4) for t in thresholds}
    return dict(type="FeatureCollection", features=feats, properties=dict(thresholds_m=list(thresholds), **summary))


def extent_steps_geojson(snapshots, transform, crs, threshold=0.1, min_area_m2=None, simplify=True):
    """FeatureCollection with the extent per time step; each feature carries t_min (for a time slider)."""
    feats = []
    for t, h in snapshots:
        feats += flood_polygons(h, transform, crs, threshold, min_area_m2, simplify, dict(t_min=round(t / 60, 1)))
    return dict(type="FeatureCollection", features=feats, properties=dict(threshold_m=threshold))


def write_geojson(fc, path):
    Path(path).write_text(json.dumps(fc, separators=(",", ":")))
    return path
