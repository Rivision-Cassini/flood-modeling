"""Synthetic test elevation models (GeoTIFF) for the flood simulation.

All rasters: EPSG:25832 (ETRS89 / UTM 32N), elevations in m (float32), NoData = -9999.
The river always flows from west (column 0) to east.
"""
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from scipy.ndimage import gaussian_filter

import sys
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "data/test_rasters")
OUT.mkdir(parents=True, exist_ok=True)
CRS = "EPSG:25832"
NODATA = -9999.0
X0, Y0 = 360000.0, 5600000.0  # upper-left corner (fictitious, roughly the Eifel)
rng = np.random.default_rng(42)


def save(name, z, dx, meta):
    transform = from_origin(X0, Y0, dx, dx)
    with rasterio.open(
        OUT / f"{name}.tif", "w", driver="GTiff", height=z.shape[0], width=z.shape[1],
        count=1, dtype="float32", crs=CRS, transform=transform, nodata=NODATA,
        compress="deflate",
    ) as dst:
        dst.write(z.astype(np.float32), 1)
    meta.update(dict(file=f"{name}.tif", shape_rows_cols=list(z.shape), dx_m=dx,
                     crs=CRS, nodata=NODATA, origin_top_left=[X0, Y0]))
    return meta


def grid(rows, cols, dx):
    y = np.arange(rows) * dx          # 0 = north (top)
    x = np.arange(cols) * dx          # 0 = west (left)
    return np.meshgrid(x, y)


metas = []

# ---------------------------------------------------------------- 01 V-shaped valley
rows, cols, dx = 200, 300, 10.0           # 2 km x 3 km
X, Y = grid(rows, cols, dx)
yc = rows * dx / 2
slope = 0.002                             # 0.2 % slope towards the east
z = 150.0 - slope * X + 0.08 * np.abs(Y - yc)   # valley sides 8 %
channel = np.abs(Y - yc) < 15             # 30 m wide river channel
z[channel] -= 2.0
metas.append(save("01_v_valley", z, dx, dict(
    description="Simple V-shaped valley with a 30 m wide, 2 m deep river channel. First functional test.",
    inflow_cells="column 0, rows 99-100 (river channel, west edge)",
    outflow="east edge open (free outflow)",
    note="Slope 0.2 %, valley sides 8 %. Water must drain towards the east.")))

# ------------------------------------------- 02 Floodplain valley with dike, embankment, depression, town
rows, cols, dx = 400, 600, 10.0           # 4 km x 6 km
X, Y = grid(rows, cols, dx)
L = cols * dx
yc = rows * dx / 2
# meandering river axis
river_y = yc + 350 * np.sin(2 * np.pi * X / 2500) * (0.6 + 0.4 * np.cos(2 * np.pi * X / 6000))
dist = np.abs(Y - river_y)
base = 120.0 - 0.0015 * X                 # valley floor slope 0.15 %
# flat floodplain (up to 600 m from the river), then rising valley slopes
z = base + np.where(dist < 600, 0.002 * dist, 1.2 + 0.12 * (dist - 600))
z = z + gaussian_filter(rng.normal(0, 0.6, z.shape), 4)          # slight surface unevenness
z[dist < 20] = base[dist < 20] - 2.5     # river channel 40 m wide, 2.5 m deep
river_cells = dist < 20

# town on a low terrace (north bank, x 2800-3600 m), 1.5 m above the floodplain
town = (X > 2800) & (X < 3600) & (Y < river_y - 120) & (Y > river_y - 500)
z[town] += 1.5
# dike (3 m high, 15 m wide) protects the town on the river side
dike = (X > 2700) & (X < 3700) & (np.abs((river_y - Y) - 90) < 7.5)
z[dike] = np.maximum(z[dike], base[dike] + 0.002 * 90 + 3.0)

# road embankment across the valley (x ~ 4600 m), 4 m high, with a 60 m opening at the river
road = np.abs(X - 4600) < 10
z[road & (dist >= 30)] = np.maximum(z[road & (dist >= 30)], base[road & (dist >= 30)] + 4.0)

# Isolated depression behind a ridge (south side, x 1200-1700 m): lies below the
# river water level but is cut off by a 4 m ridge.
# -> a bathtub model WITHOUT connectivity floods it by mistake.
cx = 1450.0
cy = float(river_y[0, int(cx / dx)]) + 420   # in the floodplain south of the river
r = np.hypot(X - cx, Y - cy)
z[r < 150] = (base - 1.5)[r < 150] + 0.004 * r[r < 150]
ridge = (r >= 150) & (r < 180)
z[ridge] = np.maximum(z[ridge], base[ridge] + 4.0)

# NoData corner (north-east) to test the boundary handling
z[:40, -60:] = NODATA
metas.append(save("02_floodplain", z, dx, dict(
    description="Meandering river in a wide floodplain with test objects.",
    inflow_cells="column 0, rows with river channel (see 02_river_mask.npy, i.e. dist<20 m)",
    outflow="east edge open",
    test_objects={
        "town": "town on the north bank, x 2800-3600 m, raised 1.5 m",
        "dike": "dike 3 m high, 15 m wide, between town and river -> tests overtopping",
        "road_embankment": "road embankment at x = 4600 m, 4 m high, 60 m opening at the river -> backwater upstream",
        "isolated_depression": f"isolated depression in the southern floodplain, centre x={cx:.0f} m, y={cy:.0f} m "
                           "(from top left), r=150 m, 4 m ring ridge -> must NOT fill up without overtopping",
        "nodata_corner": "rows 0-39, last 60 columns = -9999"})))
np.save(OUT / "02_river_mask.npy", river_cells)

# ---------------------------------------------- 03 Basin (mass conservation)
rows, cols, dx = 100, 100, 5.0
z = np.full((rows, cols), 110.0)
z[10:90, 10:90] = 100.0                    # 400 m x 400 m flat floor, 10 m walls
metas.append(save("03_basin_mass_test", z, dx, dict(
    description="Closed basin, flat floor at 100 m, walls at 110 m. For mass conservation.",
    test="Add a volume V (e.g. inflow in the centre). Expected final depth: d = V / 160000 m^2 "
         "(80x80 cells of 25 m^2 each). The water surface must become flat, sum(h)*dx^2 == V.",
    inflow_cells="e.g. row 50, column 50")))

(OUT / "README_test_rasters.json").write_text(json.dumps(metas, indent=2, ensure_ascii=False))
print("ok", [m["file"] for m in metas])
