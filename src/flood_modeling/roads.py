"""Flooded roads: road lines (e.g. from OpenStreetMap) cut to the parts that lie in water, with depth and time,
plus the roads that stay dry but are cut off because every way out is flooded.

Each road is sampled every few metres on the depth raster (no polygon clipping, no extra dependency). Runs of
samples deeper than `threshold` become one LineString feature with the deepest water on it, whether it is
impassable (deeper than `impassable_m`; 0.3 m stops most cars) and when it gets wet / impassable.

Cut off: the samples form a road network (roads that share an OSM node are connected). Impassable samples are
removed; every part of the network that no longer connects to a road leaving the simulated area is cut off
(e.g. a street between two flooded sections, or a quarter whose access roads are all under water).

    from flood_modeling.roads import flooded_roads
    fc = flooded_roads(roads, result.max_depth, transform, crs, arrival_s=result.arrival_time_s,
                       snapshots=result.snapshots)

roads: list of dicts {"coords": [[lon, lat], ...], "name": ..., "ref": ..., "highway": ..., "id": ...,
"bridge": bool, "tunnel": bool} (other keys are ignored). Bridges and tunnels are never marked as flooded (the
depth raster shows the valley floor below a bridge, not the deck; a low bridge reached by the water is not
detected), but they connect the network.
Output: GeoJSON FeatureCollection in WGS84. Feature property "kind": "impassable", "wet" (flooded but below
impassable_m) or "cut_off" (dry, not reachable from outside). Summary in the collection's properties.
The analysis uses the maximum depth of the whole event (worst case, not one moment).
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


def _runs(mask):
    """[(a, b), ...] of consecutive True runs in a bool array (b exclusive)."""
    e = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return list(zip(e[::2], e[1::2]))


def flooded_roads(roads, depth, transform, crs, threshold=0.1, impassable_m=IMPASSABLE_M, arrival_s=None,
                  snapshots=None, step=None, min_length_m=None, cut_off=True, properties=None):
    """Flooded and cut-off parts of roads as GeoJSON (WGS84). depth: max water depth [m] on the raster
    (transform, crs). arrival_s: time [s] each cell first got wet (e.g. Result.arrival_time_s); snapshots:
    [(t_s, depth)] to find when a road becomes impassable. step: sampling distance [m] (default a quarter cell).
    min_length_m: drop pieces shorter than this (default one cell). cut_off: also find cut-off roads."""
    from rasterio.transform import rowcol
    from rasterio.warp import transform as warp

    dx = abs(transform.a)
    step = step or dx / 4
    min_length_m = dx if min_length_m is None else min_length_m
    ny, nx = depth.shape
    d = np.nan_to_num(np.asarray(depth, float))
    t_imp = _first_time_over(snapshots, impassable_m) if snapshots else None
    roads = [r for r in roads if len(r.get("coords", [])) >= 2]
    n_bt = sum(1 for r in roads if r.get("bridge") or r.get("tunnel"))
    properties = dict(properties or {}, bridges_tunnels_skipped=n_bt)
    if not roads:
        return _collection([], 0.0, threshold, impassable_m, [], properties)

    # ---- sample every road (all vertices to the raster CRS at once)
    allc = np.concatenate([np.asarray(r["coords"], float) for r in roads])
    xs, ys = warp("EPSG:4326", crs, allc[:, 0].tolist(), allc[:, 1].tolist())
    xy_all = np.column_stack([xs, ys])
    samples, k0, total_m, n_nodes, shared = [], 0, 0.0, 0, {}
    for r in roads:
        ll = np.asarray(r["coords"], float)
        xy = xy_all[k0:k0 + len(ll)]
        k0 += len(ll)
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
        if s[-1] <= 0:
            continue
        bt = bool(r.get("bridge") or r.get("tunnel"))
        if not bt:
            total_m += s[-1]
        t = np.unique(np.concatenate([np.arange(0, s[-1], step), s]))   # samples + original vertices
        rr, cc = rowcol(transform, np.interp(t, s, xy[:, 0]), np.interp(t, s, xy[:, 1]))
        rr, cc = np.asarray(rr), np.asarray(cc)
        inside = (rr >= 0) & (rr < ny) & (cc >= 0) & (cc < nx)
        h = np.zeros(len(t))
        if not bt:
            h[inside] = d[rr[inside], cc[inside]]
        # node ids: original vertices are shared between roads (same OSM node = same coordinates)
        ids = np.arange(n_nodes, n_nodes + len(t))
        n_nodes += len(t)
        for vi, (lon, lat) in zip(np.searchsorted(t, s), ll):
            key = (round(lon, 7), round(lat, 7))
            ids[vi] = shared.setdefault(key, ids[vi])
        # a road leaving the simulated area (or touching its border) is a way out
        border = ~inside | (rr <= 0) | (rr >= ny - 1) | (cc <= 0) | (cc >= nx - 1)
        samples.append(dict(r=r, t=t, s=s, ll=ll, rr=rr, cc=cc, inside=inside, h=h, ids=ids, border=border, bt=bt))

    # ---- network without the impassable samples -> parts that no longer reach the outside
    reach = None
    if cut_off:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        def reachable(flooded):
            """Per node: connected to a way out, with (flooded=True) or without the impassable samples."""
            a, b = [], []
            for sm in samples:
                ok = sm["h"] < impassable_m if flooded else np.ones(len(sm["h"]), bool)
                k = np.flatnonzero(ok[:-1] & ok[1:])
                a.append(sm["ids"][k])
                b.append(sm["ids"][k + 1])
            a, b = np.concatenate(a), np.concatenate(b)
            g = coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n_nodes, n_nodes))
            _, cp = connected_components(g, directed=False)
            out = np.zeros(cp.max() + 1, bool)
            for sm in samples:
                ok = sm["h"] < impassable_m if flooded else np.ones(len(sm["h"]), bool)
                out[cp[sm["ids"][ok & sm["border"]]]] = True
            return out[cp], cp

        reach_wet, comp = reachable(True)
        reach_dry, _ = reachable(False)
        # cut off = reachable on dry roads, not any more with the flood (roads that are unconnected anyway, e.g.
        # gaps in the map data, are not counted)
        reach = reach_wet | ~reach_dry

    # ---- features
    feats, areas = [], {}
    for sm in samples:
        r, t, s, ll, h, rr, cc, inside = (sm[k] for k in ("r", "t", "s", "ll", "h", "rr", "cc", "inside"))
        lon, lat = np.interp(t, s, ll[:, 0]), np.interp(t, s, ll[:, 1])
        base = dict(name=r.get("name"), ref=r.get("ref"), highway=r.get("highway"), osm_id=r.get("id"))
        isolated = ~reach[sm["ids"]] & (h < impassable_m) if reach is not None else np.zeros(len(t), bool)

        def line(lo, hi):
            c = np.column_stack([lon[lo:hi + 1], lat[lo:hi + 1]])
            c = c[np.r_[True, np.any(np.diff(c, axis=0) != 0, axis=1)]]
            return dict(type="LineString", coordinates=np.round(c, 6).tolist())

        if not sm["bt"]:
            for a, b in _runs(h > threshold):                  # flooded pieces
                lo, hi = max(a - 1, 0), min(b, len(t) - 1)    # extend to the edge of the water
                if t[hi] - t[lo] < min_length_m:
                    continue
                idx = np.arange(a, b)
                ii = idx[inside[idx]]
                hm = float(h[a:b].max())
                p = dict(base, kind="impassable" if hm >= impassable_m else "wet", length_m=round(float(t[hi] - t[lo]), 1),
                         max_depth_m=round(hm, 2), impassable=hm >= impassable_m,
                         cut_off=bool(isolated[a:b].any()) or None)
                if arrival_s is not None and len(ii):
                    ta = np.asarray(arrival_s)[rr[ii], cc[ii]]
                    p["flooded_from_min"] = round(float(np.nanmin(ta)) / 60, 1) if np.isfinite(ta).any() else None
                if t_imp is not None and len(ii):
                    ti = t_imp[rr[ii], cc[ii]]
                    p["impassable_from_min"] = round(float(np.nanmin(ti)) / 60, 1) if np.isfinite(ti).any() else None
                feats.append(dict(type="Feature", properties={k: v for k, v in p.items() if v is not None},
                                  geometry=line(lo, hi)))
        for a, b in _runs(isolated & (h <= threshold)):        # dry but cut off
            lo, hi = max(a - 1, 0), min(b, len(t) - 1)
            if t[hi] - t[lo] < min_length_m:
                continue
            p = dict(base, kind="cut_off", length_m=round(float(t[hi] - t[lo]), 1), impassable=False, cut_off=True)
            feats.append(dict(type="Feature", properties={k: v for k, v in p.items() if v is not None},
                              geometry=line(lo, hi)))
            cid = int(comp[sm["ids"][a]])
            ar = areas.setdefault(cid, dict(length_m=0.0, names={}, lon=[], lat=[]))
            ar["length_m"] += t[hi] - t[lo]
            nm = r.get("name") or r.get("ref")
            if nm:
                ar["names"][nm] = ar["names"].get(nm, 0.0) + t[hi] - t[lo]
            ar["lon"].append(float(lon[a:b].mean()))
            ar["lat"].append(float(lat[a:b].mean()))
    area_list = sorted(({"length_km": round(float(v["length_m"]) / 1000, 2),
                         "roads": [k for k, _ in sorted(v["names"].items(), key=lambda x: -x[1])][:6],
                         "center": [round(float(np.mean(v["lon"])), 5), round(float(np.mean(v["lat"])), 5)]}
                        for v in areas.values() if v["length_m"] >= 4 * min_length_m),
                       key=lambda x: -x["length_km"])
    return _collection(feats, total_m, threshold, impassable_m, area_list, properties)


def _collection(feats, total_m, threshold, impassable_m, areas, properties):
    fl = [f for f in feats if f["properties"]["kind"] != "cut_off"]
    km = sum(f["properties"]["length_m"] for f in fl) / 1000
    km_imp = sum(f["properties"]["length_m"] for f in fl if f["properties"]["impassable"]) / 1000
    km_cut = sum(f["properties"]["length_m"] for f in feats if f["properties"]["kind"] == "cut_off") / 1000
    names = sorted({f["properties"].get("ref") or f["properties"].get("name") for f in fl
                    if f["properties"]["impassable"] and (f["properties"].get("ref") or f["properties"].get("name"))})
    return dict(type="FeatureCollection", features=feats,
                properties=dict(threshold_m=threshold, impassable_m=impassable_m, flooded_km=round(km, 2),
                                impassable_km=round(km_imp, 2), cut_off_km=round(km_cut, 2),
                                cut_off_areas=areas[:30], roads_km_in_area=round(float(total_m) / 1000, 1),
                                impassable_roads=names[:200], **(properties or {})))
