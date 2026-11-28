"""Flooded roads: road lines (e.g. from OpenStreetMap) cut to the parts that lie in water, with depth and time.

Each road is sampled every few metres on the depth raster (no polygon clipping, no extra dependency). Runs of
samples deeper than `threshold` become one LineString feature with the deepest water on it, whether it is
impassable (deeper than `impassable_m`; 0.3 m stops most cars) and when it gets wet / impassable.

    from flood_modeling.roads import flooded_roads
    fc = flooded_roads(roads, result.max_depth, transform, crs, arrival_s=result.arrival_time_s,
                       snapshots=result.snapshots)

roads: list of dicts {"coords": [[lon, lat], ...], "name": ..., "ref": ..., "highway": ..., "id": ...,
"bridge": bool, "tunnel": bool} (other keys are ignored). Bridges and tunnels are skipped: the depth raster shows
the valley floor below a bridge, not the deck (a low bridge that the water reaches is not detected).
Output: GeoJSON FeatureCollection in WGS84 with a summary in its properties.
"""
from __future__ import annotations

import numpy as np

IMPASSABLE_M = 0.3              # water depth from which a road counts as impassable for cars


def _first_time_over(snapshots, level):
    """Per cell: first snapshot time [s] with depth >= level (NaN if never)."""
    t_first = None
    for t, h in snapshots:
        if t_first is None:
            t_first = np.full(h.shape, np.nan)
        hit = np.isnan(t_first) & (np.nan_to_num(h) >= level)
        t_first[hit] = t
    return t_first


def flooded_roads(roads, depth, transform, crs, threshold=0.1, impassable_m=IMPASSABLE_M, arrival_s=None,
                  snapshots=None, step=None, min_length_m=None, properties=None):
    """Flooded parts of roads as GeoJSON (WGS84). depth: max water depth [m] on the raster (transform, crs).
    arrival_s: time [s] each cell first got wet (e.g. Result.arrival_time_s); snapshots: [(t_s, depth)] to find
    when a road becomes impassable. step: sampling distance [m] (default a quarter cell).
    min_length_m: drop pieces shorter than this (default one cell)."""
    from rasterio.transform import rowcol
    from rasterio.warp import transform as warp

    dx = abs(transform.a)
    step = step or dx / 4
    min_length_m = dx if min_length_m is None else min_length_m
    ny, nx = depth.shape
    d = np.nan_to_num(np.asarray(depth, float))
    t_imp = _first_time_over(snapshots, impassable_m) if snapshots else None

    n_skipped = sum(1 for r in roads if r.get("bridge") or r.get("tunnel"))
    roads = [r for r in roads if len(r.get("coords", [])) >= 2 and not (r.get("bridge") or r.get("tunnel"))]
    properties = dict(properties or {}, bridges_tunnels_skipped=n_skipped)
    if not roads:
        return _collection([], 0.0, threshold, impassable_m, properties)
    # all vertices to the raster CRS at once
    allc = np.concatenate([np.asarray(r["coords"], float) for r in roads])
    xs, ys = warp("EPSG:4326", crs, allc[:, 0].tolist(), allc[:, 1].tolist())
    xy_all = np.column_stack([xs, ys])

    feats, total_m, k0 = [], 0.0, 0
    for r in roads:
        ll = np.asarray(r["coords"], float)
        xy = xy_all[k0:k0 + len(ll)]
        k0 += len(ll)
        seg = np.hypot(*np.diff(xy, axis=0).T)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        if s[-1] <= 0:
            continue
        total_m += s[-1]
        t = np.unique(np.concatenate([np.arange(0, s[-1], step), s]))   # samples + original vertices
        px, py = np.interp(t, s, xy[:, 0]), np.interp(t, s, xy[:, 1])
        rr, cc = rowcol(transform, px, py)
        rr, cc = np.asarray(rr), np.asarray(cc)
        inside = (rr >= 0) & (rr < ny) & (cc >= 0) & (cc < nx)
        h = np.zeros(len(t))
        h[inside] = d[rr[inside], cc[inside]]
        wet = h > threshold
        if not wet.any():
            continue
        lon, lat = np.interp(t, s, ll[:, 0]), np.interp(t, s, ll[:, 1])
        edges = np.flatnonzero(np.diff(np.r_[0, wet.astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):           # runs [a, b) of wet samples
            lo, hi = max(a - 1, 0), min(b, len(t) - 1)        # extend to the edge of the water
            length = t[hi] - t[lo]
            if length < min_length_m:
                continue
            idx = np.arange(a, b)
            ii = idx[inside[idx]]
            p = dict(name=r.get("name"), ref=r.get("ref"), highway=r.get("highway"), osm_id=r.get("id"),
                     length_m=round(float(length), 1), max_depth_m=round(float(h[a:b].max()), 2),
                     impassable=bool(h[a:b].max() >= impassable_m))
            if arrival_s is not None and len(ii):
                ta = np.asarray(arrival_s)[rr[ii], cc[ii]]
                p["flooded_from_min"] = round(float(np.nanmin(ta)) / 60, 1) if np.isfinite(ta).any() else None
            if t_imp is not None and len(ii):
                ti = t_imp[rr[ii], cc[ii]]
                p["impassable_from_min"] = round(float(np.nanmin(ti)) / 60, 1) if np.isfinite(ti).any() else None
            coords = np.column_stack([lon[lo:hi + 1], lat[lo:hi + 1]])
            coords = coords[np.r_[True, np.any(np.diff(coords, axis=0) != 0, axis=1)]]
            feats.append(dict(type="Feature", properties={k: v for k, v in p.items() if v is not None},
                              geometry=dict(type="LineString", coordinates=np.round(coords, 6).tolist())))
    return _collection(feats, total_m, threshold, impassable_m, properties)


def _collection(feats, total_m, threshold, impassable_m, properties):
    km = sum(f["properties"]["length_m"] for f in feats) / 1000
    km_imp = sum(f["properties"]["length_m"] for f in feats if f["properties"]["impassable"]) / 1000
    names = sorted({f["properties"].get("ref") or f["properties"].get("name") for f in feats
                    if f["properties"]["impassable"] and (f["properties"].get("ref") or f["properties"].get("name"))})
    return dict(type="FeatureCollection", features=feats,
                properties=dict(threshold_m=threshold, impassable_m=impassable_m, flooded_km=round(km, 2),
                                impassable_km=round(km_imp, 2), roads_km_in_area=round(float(total_m) / 1000, 1),
                                impassable_roads=names[:200], **(properties or {})))
