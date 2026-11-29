"""Rivision render (text-free, light look) framed like the EFAS screenshot of Bad Neuenahr-Ahrweiler.
Usage: python render_rivision_match.py <render_slide_maps.py> <lon> <lat> <width_m> <out.png>"""
import importlib.util, sys
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from rasterio.warp import transform
spec = importlib.util.spec_from_file_location("m", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
lon, lat, wm, out = float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
(cx,), (cy,) = transform("EPSG:4326", m.CRS, [lon], [lat])
hm = wm * 905 / 1527
fig, ax = m.figure(1600, (cx - wm / 2, cx + wm / 2), (cy - hm / 2, cy + hm / 2))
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
fig.savefig(out, facecolor=m.BG)
print("saved", out)
