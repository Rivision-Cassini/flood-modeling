"""Raster I/O: read/write GeoTIFFs and export results for the UI."""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .common import NODATA

if TYPE_CHECKING:
    from .local_inertial import LocalInertial


def load_dem(path):
    """Read a GeoTIFF. Returns (z, profile); NoData -> NaN."""
    import rasterio
    with rasterio.open(path) as src:
        z = src.read(1).astype(np.float64)
        if abs(abs(src.res[0]) - abs(src.res[1])) > 1e-6:
            raise ValueError("Cells must be square")
        if src.crs is not None and src.crs.is_geographic:
            raise ValueError("Raster is in degrees. Please reproject to UTM (metres) first.")
        prof = dict(transform=src.transform, crs=src.crs, dx=float(src.res[0]),
                    bounds=tuple(src.bounds))
        nod = src.nodata
    if nod is not None:
        z[z == nod] = np.nan
    z[~np.isfinite(z)] = np.nan
    return z, prof


def save_raster(path, arr, prof, nodata=NODATA):
    import rasterio
    a = np.where(np.isfinite(arr), arr, nodata).astype(np.float32)
    with rasterio.open(path, "w", driver="GTiff", height=a.shape[0], width=a.shape[1], count=1,
                       dtype="float32", crs=prof["crs"], transform=prof["transform"],
                       nodata=nodata, compress="deflate", tiled=True) as dst:
        dst.write(a, 1)


def export_for_ui(outdir, prof, snaps, sim: LocalInertial, scenario: dict | None = None):
    """Writes one depth GeoTIFF per snapshot (dry = NoData), plus max. depth, arrival
    time and a JSON file with key figures and map bounds (WGS84)."""
    from rasterio.warp import transform_bounds
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    thr = 0.01
    steps = []
    for t, h in snaps:
        name = f"depth_t{int(round(t / 60)):05d}min.tif"
        save_raster(out / name, np.where(h > thr, h, np.nan), prof)
        wet = h > sim.wet_threshold
        steps.append(dict(t_s=round(t, 1), file=name,
                          wet_area_km2=round(float(wet.sum() * sim.dx ** 2 / 1e6), 4),
                          volume_m3=round(float(h.sum() * sim.dx ** 2), 1),
                          max_depth_m=round(float(h.max()), 3)))
    save_raster(out / "max_depth.tif", np.where(sim.h_max > thr, sim.h_max, np.nan), prof)
    save_raster(out / "arrival_time_min.tif", sim.t_arrival / 60.0, prof)
    b = prof["bounds"]
    wgs = transform_bounds(prof["crs"], "EPSG:4326", *b) if prof.get("crs") else None
    meta = dict(crs=str(prof.get("crs")), dx_m=sim.dx, bounds=b, bounds_wgs84=wgs,
                wet_threshold_m=sim.wet_threshold, mass_error=sim.mass_error(),
                scenario=scenario or {}, steps=steps)
    (out / "result.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return meta
