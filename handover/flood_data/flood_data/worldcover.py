"""ESA WorldCover land cover (10 m, derived from Sentinel-1/-2) on the grid of a DEM.

The classes are delivered on a 10 m grid aligned with the DEM (DEM cell size must be a multiple of 10 m),
so the flood model can turn them into Manning roughness per cell.
Class codes: 10 tree cover, 20 shrubland, 30 grassland, 40 cropland, 50 built-up, 60 bare / sparse vegetation,
70 snow and ice, 80 permanent water, 90 herbaceous wetland, 95 mangroves, 100 moss and lichen, 0 no data.

Attribution: "© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by
ESA WorldCover consortium" (CC BY 4.0).
"""
from __future__ import annotations

import math

import numpy as np

URL = ("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
       "ESA_WorldCover_10m_2021_v200_{tile}_Map.tif")
ATTRIBUTION = ("© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) "
               "processed by ESA WorldCover consortium, CC BY 4.0")
CLASSES = {10: "tree cover", 20: "shrubland", 30: "grassland", 40: "cropland", 50: "built-up",
           60: "bare / sparse vegetation", 70: "snow and ice", 80: "permanent water", 90: "herbaceous wetland",
           95: "mangroves", 100: "moss and lichen"}


def tiles(w, s, e, n):
    """Names of the 3°x3° WorldCover tiles (e.g. N48E006) touching the area (degrees)."""
    out = []
    for lat in range(int(math.floor(s / 3) * 3), int(math.ceil(n / 3) * 3), 3):
        for lon in range(int(math.floor(w / 3) * 3), int(math.ceil(e / 3) * 3), 3):
            out.append(f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}{'E' if lon >= 0 else 'W'}{abs(lon):03d}")
    return out


def classes_on_grid(transform, crs, shape, fine=10.0):
    """WorldCover classes on a fine grid (cell size `fine`, aligned with the target grid).
    Returns (classes uint8 array, fine transform)."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import Affine
    from rasterio.warp import reproject, transform_bounds
    from rasterio.windows import from_bounds

    dx = abs(transform.a)
    f = max(1, int(round(dx / fine)))
    ny, nx = shape
    ftrans = transform * Affine.scale(1 / f)
    cls = np.zeros((ny * f, nx * f), np.uint8)
    bounds = (transform.c, transform.f - ny * dx, transform.c + nx * dx, transform.f)
    w, s, e, n = transform_bounds(crs, "EPSG:4326", *bounds, densify_pts=21)
    for tile in tiles(w, s, e, n):
        with rasterio.open(URL.format(tile=tile)) as src:
            win = from_bounds(w - 0.01, s - 0.01, e + 0.01, n + 0.01, src.transform).round_offsets().round_lengths()
            data = src.read(1, window=win, boundless=True, fill_value=0)
            reproject(data, cls, src_transform=src.window_transform(win), src_crs=src.crs, src_nodata=0,
                      dst_transform=ftrans, dst_crs=crs, dst_nodata=0, resampling=Resampling.nearest)
    return cls, ftrans


def write_for_dem(dem_path, out_path):
    """Write WorldCover classes (uint8, 10 m) aligned with the DEM at dem_path. Returns {class: share}."""
    import rasterio
    with rasterio.open(dem_path) as d:
        transform, crs, shape = d.transform, d.crs, d.shape
    cls, ftrans = classes_on_grid(transform, crs, shape)
    with rasterio.open(out_path, "w", driver="GTiff", height=cls.shape[0], width=cls.shape[1], count=1,
                       dtype="uint8", crs=crs, transform=ftrans, nodata=0, compress="deflate", tiled=True) as o:
        o.write(cls, 1)
        o.update_tags(source="ESA WorldCover 2021 v200", attribution=ATTRIBUTION)
    v, c = np.unique(cls, return_counts=True)
    return {CLASSES.get(int(k), str(int(k))): round(float(n / cls.size), 4) for k, n in zip(v, c)}
