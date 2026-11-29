"""Two text-free map crops of the same window around Bad Neuenahr-Ahrweiler:
efas_scale.png  - river cells on a 1-arcminute grid (km scale), the resolution of a European river forecast
rivision.png    - Rivision's 20 m flood with the flooded roads
The EFAS image is an illustration of the grid scale, not EFAS output. Usage: python ... <render_slide_maps.py>"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import to_rgb
from rasterio.warp import transform

spec = importlib.util.spec_from_file_location("m", sys.argv[1])
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "clean" / "compare"
OUT.mkdir(parents=True, exist_ok=True)

cx = (m.PLACES["Ahrweiler"][0] + m.PLACES["Bad Neuenahr"][0]) / 2 + 400
cy = (m.PLACES["Ahrweiler"][1] + m.PLACES["Bad Neuenahr"][1]) / 2 - 150
W_M = 9000
H_M = W_M * 800 / 1840
XL, YL = (cx - W_M / 2, cx + W_M / 2), (cy - H_M / 2, cy + H_M / 2)

# river line (WGS84)
line = np.array(json.loads((ROOT / "data/ahr/ahr_river.geojson").read_text())["features"][0]["geometry"]["coordinates"])
dens = []
for (x0, y0), (x1, y1) in zip(line[:-1], line[1:]):
    n = max(int(np.hypot(x1 - x0, y1 - y0) / 0.002), 1)
    dens += [(x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n) for k in range(n)]
dens = np.array(dens)
rx, ry = transform("EPSG:4326", m.CRS, dens[:, 0].tolist(), dens[:, 1].tolist())

# ---------- EFAS-scale: 1 arcminute cells along the river ----------
fig, ax = m.figure(1840, XL, YL)
step = 1 / 60
cells = {(int(np.floor(lo / step)), int(np.floor(la / step))) for lo, la in dens}
polys = []
for i, j in cells:
    lons = [i * step, (i + 1) * step, (i + 1) * step, i * step]
    lats = [j * step, j * step, (j + 1) * step, (j + 1) * step]
    xs, ys = transform("EPSG:4326", m.CRS, lons, lats)
    polys.append(list(zip(xs, ys)))
ax.add_collection(PolyCollection(polys, facecolors=[(*to_rgb("#F2B632"), 0.78)], edgecolors="#B07A10", linewidths=2.0,
                                 zorder=3))
ax.add_collection(LineCollection([list(zip(rx, ry))], colors="#2b7fd0", linewidths=2.2, zorder=4))
fig.savefig(OUT / "efas_scale.png", facecolor=m.BG)

# ---------- Rivision: 20 m flood and flooded roads ----------
fig, ax = m.figure(1840, XL, YL)
m.water(ax, alpha=0.6, interp="bilinear")
inv = ~m.T20
widths = {"21120": 2.6, "2111-": 2.8, "21121": 2.2, "21122": 1.4, "21124": 0.8}
wet, dry, ww, dw = [], [], [], []
for f in m.ems("transportationL"):
    p = f["properties"]
    if not str(p.get("obj_type", "")).startswith(("211", "214")):
        continue
    lw = next((v for k, v in widths.items() if str(p.get("info", "")).startswith(k)), 1.2)
    g = m.to_utm(f["geometry"])
    for ln in (g["coordinates"] if g["type"] == "MultiLineString" else [g["coordinates"]]):
        if len(ln) < 2:
            continue
        pts = m.densify([tuple(c[:2]) for c in ln])
        cols, rows = inv * (pts[:, 0], pts[:, 1])
        r = np.clip(rows.astype(int), 0, m.SHAPE[0] - 1); c = np.clip(cols.astype(int), 0, m.SHAPE[1] - 1)
        on = m.depth[r, c] > 0.1
        for k in range(len(pts) - 1):
            (wet if (on[k] or on[k + 1]) else dry).append([pts[k], pts[k + 1]])
            (ww if (on[k] or on[k + 1]) else dw).append(lw)
ax.add_collection(LineCollection(dry, colors=[(*to_rgb("#6d7f8b"), 0.55)], linewidths=np.array(dw) * 0.9, zorder=3))
ax.add_collection(LineCollection(wet, colors="white", linewidths=np.array(ww) * 2.4, zorder=4, capstyle="round"))
ax.add_collection(LineCollection(wet, colors=m.ROAD, linewidths=np.array(ww) * 1.4, zorder=5, capstyle="round"))
fig.savefig(OUT / "rivision.png", facecolor=m.BG)
print("done", OUT, len(cells), "cells")
