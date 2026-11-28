"""River discharge from EFAS (Copernicus European Flood Awareness System), historical simulation v5
(about 1.5 km grid, 6-hour means), as an inflow time series for the flood model.

Prerequisite (one-time): free account at the CEMS Early Warning Data Store (https://ewds.climate.copernicus.eu),
accept the EFAS licence on the dataset page, create ~/.cdsapirc with
    url: https://ewds.climate.copernicus.eu/api
    key: <personal API key from the profile page>
and `pip install cdsapi`.

dis06 is the mean over the previous 6 hours; the value is placed at the middle of that interval. A 6-hour mean
flattens a fast flood peak. Written from the public API description, not yet tested with real data.
Source: Copernicus Emergency Management Service, EFAS (CEMS-FLOODS datasets licence).
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np


def download(lon, lat, start, hours, out_discharge, out_upstream=None, pad=0.2):
    """Request EFAS 6-hourly discharge (and optionally upstream area) around (lon, lat) for the period
    start .. start + hours (datetime, UTC). Returns True if the upstream area was downloaded too."""
    import cdsapi
    end = start + dt.timedelta(hours=hours)
    days = sorted({(start + dt.timedelta(hours=h)).strftime("%d")
                   for h in range(-12, int((end - start).total_seconds() // 3600) + 13)})
    common = dict(system_version=["version_5_0"], model_levels="surface_level", hyear=[start.strftime("%Y")],
                  hmonth=[start.strftime("%m")], hday=days, time=["00:00", "06:00", "12:00", "18:00"],
                  data_format="netcdf", download_format="unarchived",
                  area=[round(lat + pad, 3), round(lon - pad, 3), round(lat - pad, 3), round(lon + pad, 3)])
    c = cdsapi.Client()
    c.retrieve("efas-historical", dict(common, variable=["river_discharge_in_the_last_6_hours"]), str(out_discharge))
    if out_upstream is None:
        return False
    try:
        c.retrieve("efas-historical", dict(common, variable=["upstream_area"]), str(out_upstream))
        return True
    except Exception as e:  # only used to pick the river cell
        print("Note: upstream_area not downloaded:", e)
        return False


def read_netcdf(path, prefer=("dis06", "dis", "upArea", "uparea", "ups")):
    """Read a variable from NetCDF via GDAL: (data[t, y, x], lon[x], lat[y], times[t] or None)."""
    import rasterio
    with rasterio.open(path) as s:
        subs = s.subdatasets
    name = path
    if subs:
        name = next((sd for p in prefer for sd in subs if sd.split(":")[-1] == p), subs[0])
    with rasterio.open(name) as s:
        data = s.read().astype(float)
        if s.nodata is not None:
            data[data == s.nodata] = np.nan
        t = s.transform
        lon = t.c + t.a * (np.arange(s.width) + 0.5)
        lat = t.f + t.e * (np.arange(s.height) + 0.5)
        tags = [s.tags(b) for b in range(1, s.count + 1)]
        units = s.tags().get("time#units") or s.tags().get("valid_time#units")
    times = None
    key = next((k for k in ("NETCDF_DIM_valid_time", "NETCDF_DIM_time") if k in tags[0]), None)
    if key and units and "since" in units:
        step, ref = units.split(" since ")
        ref = dt.datetime.fromisoformat(ref.strip().replace("Z", "").split("+")[0])
        mult = {"seconds": 1, "hours": 3600, "days": 86400}[step.strip()]
        times = [ref + dt.timedelta(seconds=float(tg[key]) * mult) for tg in tags]
    return data, lon, lat, times


def inflow_series(discharge_nc, lon0, lat0, start, hours, upstream_nc=None, radius_km=3.0):
    """Discharge series at the EFAS river cell near (lon0, lat0): cell with the largest upstream area within
    radius_km (or largest mean discharge). Returns (time_h relative to start, q_m3s, info dict)."""
    dis, lon, lat, times = read_netcdf(discharge_nc)
    if times is None:
        raise ValueError("time axis not found in the NetCDF")
    LON, LAT = np.meshgrid(lon, lat)
    dist = np.hypot((LON - lon0) * 111.3 * np.cos(np.radians(lat0)), (LAT - lat0) * 111.3)
    near = dist <= radius_km
    if upstream_nc and Path(upstream_nc).exists():
        score, how = np.where(near, np.nan_to_num(read_netcdf(upstream_nc)[0][0], nan=-1), -1), "largest upstream area"
    else:
        score, how = np.where(near, np.nan_to_num(np.nanmean(dis, axis=0), nan=-1), -1), "largest mean discharge"
    iy, ix = np.unravel_index(np.argmax(score), score.shape)
    mid = [tt - dt.timedelta(hours=3) for tt in times]
    th = np.array([(m - start).total_seconds() / 3600 for m in mid])
    keep = (th >= -6) & (th <= hours + 6)
    info = dict(cell_lon=float(lon[ix]), cell_lat=float(lat[iy]), distance_km=float(dist[iy, ix]), selected_by=how)
    return th[keep], dis[:, iy, ix][keep], info


def write_csv(time_h, q, path):
    """CSV with columns time_h,q_m3s (the inflow format of the flood model)."""
    np.savetxt(path, np.c_[time_h, q], delimiter=",", header="time_h,q_m3s", comments="", fmt="%.3f")
    return path
