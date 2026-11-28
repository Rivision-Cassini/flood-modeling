"""DGM1 Rhineland-Palatinate (1 m terrain model from airborne laser scanning, open data).

The state survey office (LVermGeo) publishes 1 x 1 km GeoTIFF tiles. A Metalink index (.meta4) lists every
tile with its size and SHA-256 checksum. This module selects the tiles for an area and downloads them.

Licence: Datenlizenz Deutschland - Namensnennung - 2.0 (dl-de/by-2-0); commercial use allowed with attribution.
Attribution: "©GeoBasis-DE / LVermGeoRP<year of retrieval>, dl-de/by-2-0, www.lvermgeo.rlp.de [Daten bearbeitet]"
Tiles are in ETRS89 / UTM 32N (EPSG:25832), heights DHHN2016, NoData -9999.
Other German states publish DGM1 too, each with its own portal; the tile logic is similar.
"""
from __future__ import annotations

import hashlib
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

STATE_INDEX = "https://geobasis-rlp.de/data/dgm1/current/meta4/dgm1_tif_07.meta4"          # all of RLP (~12 MB)
DISTRICT_INDEX = "https://geobasis-rlp.de/data/dgm1/current/meta4/dgm1_tif_07{code}.meta4"  # e.g. code 131 = Ahrweiler
ATTRIBUTION = "©GeoBasis-DE / LVermGeoRP{year}, dl-de/by-2-0, www.lvermgeo.rlp.de [Daten bearbeitet]"
_UA = {"User-Agent": "flood-data/0.1"}


def read_index(source=STATE_INDEX, cache=None):
    """Tile list from a Metalink index (URL or local file): list of dicts with name, east_km, north_km,
    year, size, sha256, url. With cache=path the downloaded index is kept and reused."""
    if cache and Path(cache).exists():
        text = Path(cache).read_text()
    elif str(source).startswith("http"):
        with urllib.request.urlopen(urllib.request.Request(source, headers=_UA), timeout=120) as r:
            text = r.read().decode()
        if cache:
            Path(cache).write_text(text)
    else:
        text = Path(source).read_text()
    tiles = []
    for m in re.finditer(r'<file name="(dgm1_32_(\d{3})_(\d{4})_1_rp_(\d{4})\.tif)">\s*<size>(\d+)</size>\s*'
                         r'<hash type="sha-256">([0-9a-f]+)</hash>\s*<url>([^<]+)</url>', text):
        name, e, n, y, size, sha, url = m.groups()
        tiles.append(dict(name=name, east_km=int(e), north_km=int(n), year=int(y), size=int(size), sha256=sha,
                          url=url.strip()))
    return tiles


def tiles_for_bounds(tiles, bounds_utm):
    """Tiles that intersect (left, bottom, right, top) in EPSG:25832 metres."""
    left, bottom, right, top = bounds_utm
    return [t for t in tiles if t["east_km"] * 1000 < right and (t["east_km"] + 1) * 1000 > left
            and t["north_km"] * 1000 < top and (t["north_km"] + 1) * 1000 > bottom]


def bounds_from_wgs84(bbox_wgs84):
    """(W, S, E, N) in degrees -> (left, bottom, right, top) in EPSG:25832."""
    from rasterio.warp import transform_bounds
    return transform_bounds("EPSG:4326", "EPSG:25832", *bbox_wgs84, densify_pts=21)


def download_tiles(tiles, out_dir, workers=6, verify=True):
    """Download tiles into out_dir (skips files that exist with a correct checksum). Returns the paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def ok(path, t):
        return path.exists() and (not verify or hashlib.sha256(path.read_bytes()).hexdigest() == t["sha256"])

    def one(t):
        path = out / t["name"]
        if ok(path, t):
            return path
        for _ in range(3):
            with urllib.request.urlopen(urllib.request.Request(t["url"], headers=_UA), timeout=300) as r:
                path.write_bytes(r.read())
            if ok(path, t):
                return path
        raise RuntimeError(f"checksum mismatch: {t['name']}")

    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(one, tiles))
