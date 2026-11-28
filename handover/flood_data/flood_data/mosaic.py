"""Merge elevation tiles (e.g. DGM1, 1 x 1 km GeoTIFF) into one raster, averaging to the target cell size.

The target grid is aligned to multiples of dx. Missing tiles become NoData. Averaging keeps elevations when
coarsening, but very narrow dikes (narrower than dx) get flattened.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

NODATA = -9999.0


def mosaic_tiles(tiles, out_path, dx, bounds=None, like=None, source=None):
    """tiles: folder or list of GeoTIFFs. Area from bounds (left, bottom, right, top, in the tiles' CRS) or
    from an existing raster like=path. Writes a float32 GeoTIFF and returns (path, used_tiles, nodata_share)."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.warp import reproject
    from rasterio.windows import Window, transform as win_transform

    files = sorted(Path(tiles).glob("*.tif")) if not isinstance(tiles, (list, tuple)) else [Path(t) for t in tiles]
    if not files:
        raise ValueError("no tiles found")
    with rasterio.open(files[0]) as s0:
        crs = s0.crs
    if like:
        with rasterio.open(like) as ref:
            b, crs = ref.bounds, ref.crs
        left, bottom, right, top = b.left, b.bottom, b.right, b.top
    elif bounds:
        left, bottom, right, top = bounds
    else:
        raise ValueError("give bounds or like")
    left, bottom = math.floor(left / dx) * dx, math.floor(bottom / dx) * dx
    right, top = math.ceil(right / dx) * dx, math.ceil(top / dx) * dx
    nx, ny = int(round((right - left) / dx)), int(round((top - bottom) / dx))
    trans = from_origin(left, top, dx, dx)
    dst = np.full((ny, nx), np.nan, np.float32)
    used = 0
    for f in files:
        with rasterio.open(f) as src:
            tb = src.bounds
            if tb.right <= left or tb.left >= right or tb.top <= bottom or tb.bottom >= top:
                continue
            c0 = max(0, int(math.floor((tb.left - left) / dx)))
            c1 = min(nx, int(math.ceil((tb.right - left) / dx)))
            r0 = max(0, int(math.floor((top - tb.top) / dx)))
            r1 = min(ny, int(math.ceil((top - tb.bottom) / dx)))
            win = Window(c0, r0, c1 - c0, r1 - r0)
            tmp = np.full((r1 - r0, c1 - c0), np.nan, np.float32)
            reproject(rasterio.band(src, 1), tmp, src_nodata=src.nodata, dst_transform=win_transform(win, trans),
                      dst_crs=crs, dst_nodata=np.nan, resampling=Resampling.average)
            sub = dst[r0:r1, c0:c1]
            np.copyto(sub, tmp, where=np.isfinite(tmp) & ~np.isfinite(sub))
            used += 1
    out = np.where(np.isfinite(dst), dst, NODATA).astype(np.float32)
    with rasterio.open(out_path, "w", driver="GTiff", height=ny, width=nx, count=1, dtype="float32", crs=crs,
                       transform=trans, nodata=NODATA, compress="deflate", tiled=True) as o:
        o.write(out, 1)
        o.update_tags(source=source or f"mosaic of {used} tiles")
    return out_path, used, float(np.isnan(dst).mean())
