"""Manning roughness from land cover classes.

The flood model takes Manning's n per cell. With ESA WorldCover classes (10 m, delivered by the data side)
this module turns them into n using typical values after Chow (1959) and averages them onto the model grid.
"""
from __future__ import annotations

import numpy as np

# ESA WorldCover class -> Manning n. Built-up is set high because a terrain model (DTM) does not contain the
# buildings: the roughness stands in for their retarding effect.
MANNING_WORLDCOVER = {10: 0.10, 20: 0.07, 30: 0.035, 40: 0.04, 50: 0.12, 60: 0.03, 70: 0.03,
                      80: 0.03, 90: 0.06, 95: 0.08, 100: 0.035}
WORLDCOVER_CLASSES = {10: "tree cover", 20: "shrubland", 30: "grassland", 40: "cropland", 50: "built-up",
                      60: "bare / sparse vegetation", 70: "snow and ice", 80: "permanent water",
                      90: "herbaceous wetland", 95: "mangroves", 100: "moss and lichen"}


def manning_from_classes(classes, factor=1, table=None, default=0.035):
    """Class raster (e.g. WorldCover, uint8) -> Manning n. If the class raster is `factor` times finer than the
    model grid (e.g. 10 m classes on a 20 m grid: factor 2), n is averaged over each block.
    Unknown classes and 0 (no data) get `default`."""
    lut = np.full(256, default)
    for k, v in (table or MANNING_WORLDCOVER).items():
        lut[int(k)] = v
    n = lut[np.asarray(classes, dtype=np.uint8)]
    if factor > 1:
        ny, nx = n.shape[0] // factor, n.shape[1] // factor
        n = n[:ny * factor, :nx * factor].reshape(ny, factor, nx, factor).mean(axis=(1, 3))
    return n


def manning_from_landcover_file(path, dem_profile, table=None, default=0.035):
    """Read a land cover GeoTIFF that is aligned with the DEM (same origin, cell size dx / factor) and return
    n on the DEM grid. Falls back to reprojection (mode) if the grids are not aligned."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import reproject

    dx = dem_profile["dx"]
    tr = dem_profile["transform"]
    with rasterio.open(path) as s:
        f = int(round(dx / abs(s.transform.a)))
        aligned = (f >= 1 and abs(dx / abs(s.transform.a) - f) < 1e-6 and abs(s.transform.c - tr.c) < 1e-6
                   and abs(s.transform.f - tr.f) < 1e-6 and s.crs == dem_profile["crs"])
        if aligned:
            cls = s.read(1)
        else:
            f = 1
            ny, nx = dem_profile["shape"]
            cls = np.zeros((ny, nx), np.uint8)
            reproject(rasterio.band(s, 1), cls, dst_transform=tr, dst_crs=dem_profile["crs"],
                      resampling=Resampling.mode)
    n = manning_from_classes(cls, factor=f, table=table, default=default)
    ny, nx = dem_profile["shape"]
    out = np.full((ny, nx), default)
    out[:min(ny, n.shape[0]), :min(nx, n.shape[1])] = n[:ny, :nx]
    return out
