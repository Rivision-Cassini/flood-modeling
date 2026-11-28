"""River course from OpenStreetMap (Overpass API) as one line in flow direction.

OSM river ways point downstream by convention; the pieces are chained into one line.
Data © OpenStreetMap contributors, ODbL.
"""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

OVERPASS = "https://overpass-api.de/api/interpreter"
ATTRIBUTION = "© OpenStreetMap contributors, ODbL"


def fetch_river_ways(name, bbox_wgs84, timeout=120):
    """All ways tagged waterway=river with this name in bbox (W, S, E, N). List of (n, 2) arrays (lon, lat)."""
    w, s, e, n = bbox_wgs84
    q = f'[out:json][timeout:90];way["waterway"="river"]["name"="{name}"]({s},{w},{n},{e});out geom;'
    req = urllib.request.Request(OVERPASS, data=urllib.parse.urlencode({"data": q}).encode(),
                                 headers={"User-Agent": "flood-data/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.load(r)
    return [np.array([(p["lon"], p["lat"]) for p in el["geometry"]]) for el in data["elements"]]


def chain_lines(lines):
    """Join pieces (each in flow direction) into one continuous line (lon, lat)."""
    lines = [np.asarray(l, float) for l in lines]
    key = lambda p: (round(p[0], 7), round(p[1], 7))  # noqa: E731
    starts = {key(l[0]): i for i, l in enumerate(lines)}
    ends = {key(l[-1]) for l in lines}
    first = [i for i, l in enumerate(lines) if key(l[0]) not in ends]
    if len(first) != 1:
        raise ValueError(f"river course is not uniquely connected ({len(first)} starting points)")
    out, i, seen = [lines[first[0]]], first[0], {first[0]}
    while key(lines[i][-1]) in starts:
        i = starts[key(lines[i][-1])]
        if i in seen:
            break
        seen.add(i)
        out.append(lines[i][1:])
    return np.concatenate(out)


def fetch_river_line(name, bbox_wgs84, pad=0.02):
    """River `name` around bbox (W, S, E, N; padded by pad degrees) as one line (n, 2) in flow direction."""
    w, s, e, n = bbox_wgs84
    return chain_lines(fetch_river_ways(name, (w - pad, s - pad, e + pad, n + pad)))


def write_geojson(line, path, name="river"):
    """Line (lon, lat) as GeoJSON FeatureCollection with one LineString in flow direction."""
    fc = dict(type="FeatureCollection", features=[dict(
        type="Feature", properties=dict(name=name, direction="downstream", attribution=ATTRIBUTION),
        geometry=dict(type="LineString", coordinates=np.round(np.asarray(line), 7).tolist()))])
    Path(path).write_text(json.dumps(fc))
    return path
