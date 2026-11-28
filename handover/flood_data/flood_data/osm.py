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


def _overpass(query, timeout=120, tries=3):
    """Run an Overpass query; retries on busy-server errors (429, 502, 503, 504) with a growing pause."""
    import time
    import urllib.error
    req = urllib.request.Request(OVERPASS, data=urllib.parse.urlencode({"data": query}).encode(),
                                 headers={"User-Agent": "flood-data/0.1"})
    for k in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 502, 503, 504) or k == tries - 1:
                raise RuntimeError(f"OpenStreetMap (Overpass) answered HTTP {e.code}; try again in a minute") from e
            time.sleep(10 * (k + 1))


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


def fetch_all_rivers(bbox_wgs84, timeout=120):
    """All ways tagged waterway=river in bbox (W, S, E, N), grouped by name: {name: [(n, 2) arrays]}.
    Ways without a name are left out (they cannot be joined reliably)."""
    w, s, e, n = bbox_wgs84
    q = f'[out:json][timeout:90];way["waterway"="river"]["name"]({s},{w},{n},{e});out geom;'
    data = _overpass(q, timeout)
    out = {}
    for el in data["elements"]:
        name = el.get("tags", {}).get("name")
        if name and el.get("geometry"):
            out.setdefault(name, []).append(np.array([(p["lon"], p["lat"]) for p in el["geometry"]]))
    return out


def _length_m(line):
    lat = np.radians(np.mean(line[:, 1]))
    d = np.diff(line, axis=0) * [111320 * np.cos(lat), 110540]
    return float(np.hypot(d[:, 0], d[:, 1]).sum())


def longest_chain(lines):
    """Join pieces (each in flow direction) into the longest continuous line. Unlike chain_lines this
    tolerates side arms and gaps: it follows the longest path through the joined pieces."""
    lines = [np.asarray(l, float) for l in lines if len(l) >= 2]
    key = lambda p: (round(p[0], 7), round(p[1], 7))  # noqa: E731
    by_start = {}
    for i, l in enumerate(lines):
        by_start.setdefault(key(l[0]), []).append(i)
    lengths = [_length_m(l) for l in lines]
    best = {}                                          # piece -> (length to the end, next piece)

    def walk(i, stack=()):
        if i in best:
            return best[i][0]
        nxt = [j for j in by_start.get(key(lines[i][-1]), []) if j not in stack and j != i]
        options = [(walk(j, stack + (i,)), j) for j in nxt]
        tail, j = max(options) if options else (0.0, None)
        best[i] = (lengths[i] + tail, j)
        return best[i][0]

    for i in range(len(lines)):
        walk(i)
    i = max(best, key=lambda k: best[k][0])
    out, seen = [lines[i]], {i}
    while best[i][1] is not None and best[i][1] not in seen:
        i = best[i][1]
        seen.add(i)
        out.append(lines[i][1:])
    return np.concatenate(out)


def _inside(line, bbox):
    w, s, e, n = bbox
    return (line[:, 0] > w) & (line[:, 0] < e) & (line[:, 1] > s) & (line[:, 1] < n)


def main_river(bbox_wgs84, name=None, pad=0.05, rivers=None):
    """The river to simulate in bbox (W, S, E, N): the one with the longest course inside the box that enters
    and leaves it (first and last point outside). With name, only that river. Returns (name, line (n, 2)
    lon/lat in flow direction, length inside in m). Raises ValueError with a readable message if none fits."""
    w, s, e, n = bbox_wgs84
    if rivers is None:
        rivers = fetch_all_rivers((w - pad, s - pad, e + pad, n + pad))
    if name is not None:
        rivers = {k: v for k, v in rivers.items() if k.lower() == name.lower()}
        if not rivers:
            raise ValueError(f"no river named '{name}' in OpenStreetMap around this area")
    candidates = []
    for k, ways in rivers.items():
        line = longest_chain(ways)
        ins = _inside(line, bbox_wgs84)
        if not ins.any() or ins[0] or ins[-1]:
            continue                                   # must enter and leave the box
        inside_len = _length_m(line[max(0, ins.argmax() - 1): len(ins) - ins[::-1].argmax() + 1])
        candidates.append((inside_len, k, line))
    if not candidates:
        what = f"river '{name}'" if name else "river"
        raise ValueError(f"no {what} crosses the area (it must enter on one side and leave on another); "
                         "draw a larger rectangle along the river")
    inside_len, k, line = max(candidates, key=lambda c: c[0])
    return k, line, inside_len


ROAD_TYPES = ("motorway|motorway_link|trunk|trunk_link|primary|primary_link|secondary|secondary_link|tertiary|"
              "tertiary_link|unclassified|residential|living_street|service|road")


def fetch_roads(bbox_wgs84, types=ROAD_TYPES, timeout=180):
    """Roads for cars in bbox (W, S, E, N): list of dicts {id, coords [[lon, lat], ...], name, ref, highway,
    bridge, tunnel} (bridge/tunnel: True for OSM bridge=*/tunnel=* other than "no").
    Footpaths, cycleways and field tracks are left out (types: OSM highway values separated by |)."""
    w, s, e, n = bbox_wgs84
    q = f'[out:json][timeout:150];way["highway"~"^({types})$"]({s},{w},{n},{e});out geom;'
    data = _overpass(q, timeout)
    out = []
    for el in data["elements"]:
        g = el.get("geometry")
        if not g or len(g) < 2:
            continue
        t = el.get("tags", {})
        out.append(dict(id=el["id"], coords=[[round(p["lon"], 7), round(p["lat"], 7)] for p in g],
                        name=t.get("name"), ref=t.get("ref"), highway=t.get("highway"),
                        bridge=t.get("bridge") not in (None, "no"), tunnel=t.get("tunnel") not in (None, "no")))
    return out


def write_geojson(line, path, name="river"):
    """Line (lon, lat) as GeoJSON FeatureCollection with one LineString in flow direction."""
    fc = dict(type="FeatureCollection", features=[dict(
        type="Feature", properties=dict(name=name, direction="downstream", attribution=ATTRIBUTION),
        geometry=dict(type="LineString", coordinates=np.round(np.asarray(line), 7).tolist()))])
    Path(path).write_text(json.dumps(fc))
    return path
