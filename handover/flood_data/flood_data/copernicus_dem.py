"""Copernicus DEM GLO-30 for an area, reprojected to a metric grid.

Source: open COG tiles on AWS (no login), 1°x1° tiles in EPSG:4326.
Result: ETRS89 / UTM (zone chosen automatically, e.g. EPSG:25832), float32, NoData -9999.
GLO-30 is a surface model (DSM): buildings and forest are included.

Attribution (modified data): "produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus
Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved"
"""
from __future__ import annotations

import math

import numpy as np

URL = ("https://copernicus-dem-30m.s3.amazonaws.com/"
       "Copernicus_DSM_COG_10_{lat}_00_{lon}_00_DEM/Copernicus_DSM_COG_10_{lat}_00_{lon}_00_DEM.tif")
NODATA = -9999.0
ATTRIBUTION = ("produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH "
               "2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved")


def _tile_name(lat, lon):
    return f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}", f"{'E' if lon >= 0 else 'W'}{abs(lon):03d}"


def utm_epsg(lon):
    """ETRS89 / UTM zone for a longitude (valid for Europe, zones 28-38)."""
    return 25800 + int((lon + 180) // 6) + 1


def download_glo30(bbox_wgs84, out_path, dx=30.0, epsg=None, url_template=URL):
    """Fetch GLO-30 for bbox (W, S, E, N in degrees) and write a GeoTIFF on a dx grid in UTM.
    Only the needed parts of the tiles are read over HTTP. Returns the output path."""
    import rasterio
    from rasterio.crs import CRS
    from rasterio.enums import Resampling
    from rasterio.merge import merge
    from rasterio.transform import from_origin
    from rasterio.warp import reproject, transform_bounds

    w, s, e, n = bbox_wgs84
    if not (w < e and s < n):
        raise ValueError("bbox must be W S E N with W<E and S<N")
    srcs = []
    for lat in range(math.floor(s), math.ceil(n)):
        for lon in range(math.floor(w), math.ceil(e)):
            la, lo = _tile_name(lat, lon)
            try:
                srcs.append(rasterio.open(url_template.format(lat=la, lon=lo)))
            except Exception:
                pass                                   # no tile (sea)
    if not srcs:
        raise RuntimeError("no GLO-30 tiles found for this area")
    pad = 0.01
    mosaic, mtrans = merge(srcs, bounds=(w - pad, s - pad, e + pad, n + pad), nodata=NODATA)
    src_crs = srcs[0].crs
    for sd in srcs:
        sd.close()

    epsg = epsg or utm_epsg((w + e) / 2)
    dst_crs = CRS.from_epsg(epsg)
    left, bottom, right, top = transform_bounds("EPSG:4326", dst_crs, w, s, e, n, densify_pts=21)
    left, top = math.floor(left / dx) * dx, math.ceil(top / dx) * dx
    right, bottom = math.ceil(right / dx) * dx, math.floor(bottom / dx) * dx
    cols, rows = int(round((right - left) / dx)), int(round((top - bottom) / dx))
    trans = from_origin(left, top, dx, dx)
    dst = np.full((rows, cols), NODATA, dtype=np.float32)
    reproject(mosaic[0].astype(np.float32), dst, src_transform=mtrans, src_crs=src_crs, src_nodata=NODATA,
              dst_transform=trans, dst_crs=dst_crs, dst_nodata=NODATA,
              resampling=Resampling.average if dx > 35 else Resampling.bilinear)
    with rasterio.open(out_path, "w", driver="GTiff", height=rows, width=cols, count=1, dtype="float32",
                       crs=dst_crs, transform=trans, nodata=NODATA, compress="deflate", tiled=True) as o:
        o.write(dst, 1)
        o.update_tags(source="Copernicus DEM GLO-30 (DSM)", attribution=ATTRIBUTION, bbox_wgs84=f"{w},{s},{e},{n}")
    return out_path
