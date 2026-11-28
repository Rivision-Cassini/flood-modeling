"""Clean pitch image without any text (1920x1080) from a finished backend bbox job. Run from flood-modeling."""
import json, numpy as np, rasterio, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patheffects as pe
from rasterio.warp import transform as warp
from scipy.ndimage import gaussian_filter

job = "/Users/janniskoberg/PycharmProjects/flood-backend/results/66f02a16d921"
with rasterio.open(f"{job}/input/dem.tif") as s:
    z = s.read(1).astype(float); z[z == s.nodata] = np.nan; T, crs = s.transform, s.crs
with rasterio.open(f"{job}/ui/max_depth.tif") as s:
    d = s.read(1).astype(float)
ny, nx = z.shape; dx = T.a
ext = (T.c, T.c + nx * dx, T.f - ny * dx, T.f)

# hillshade
zf = np.where(np.isfinite(z), z, np.nanmean(z))
gy, gx = np.gradient(zf, dx)
slope = np.arctan(2.2 * np.hypot(gx, gy)); asp = np.arctan2(-gx, gy)
az, alt = np.radians(315), np.radians(40)
hs = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - asp)
hs = np.clip(hs, 0, 1)
elev = (zf - np.nanpercentile(zf, 2)) / (np.nanpercentile(zf, 98) - np.nanpercentile(zf, 2))
base = 0.10 + 0.22 * hs + 0.06 * np.clip(elev, 0, 1)
bg = np.dstack([base * 0.75, base * 0.85, base * 1.05]).clip(0, 1)

wet = d > 0.1
cmap = LinearSegmentedColormap.from_list("flood", ["#b8f3ff", "#3fc8ff", "#1677ff", "#2a2fd6"])
dn = np.clip(np.log1p(np.nan_to_num(d).clip(0)) / np.log1p(6), 0, 1)
rgba = cmap(dn); rgba[..., 3] = np.where(wet, 0.95, 0)
glow = gaussian_filter(wet.astype(float), 6); glow = glow / glow.max()
grgba = np.zeros((ny, nx, 4)); grgba[..., :3] = [0.25, 0.75, 1.0]; grgba[..., 3] = 0.55 * glow

W, H = 19.2, 10.8
fig = plt.figure(figsize=(W, H), dpi=100, facecolor="#070b14")
ax = fig.add_axes([0.0, 0.0, 1.0, 1.0]); ax.set_facecolor("#070b14")
# full bleed: the terrain fills the 16:9 frame (no visible edges); river enters left, leaves right
inset = 2 * dx
Hm = (ext[3] - ext[2]) - 2 * inset
Wm = Hm * W / H
x_lo = ext[0] + 600; x_hi = x_lo + Wm
ax.set_xlim(x_lo, x_hi); ax.set_ylim(ext[2] + inset, ext[3] - inset)
ax.imshow(bg, extent=ext, interpolation="bilinear")
ax.imshow(grgba, extent=ext, interpolation="bilinear")
ax.imshow(rgba, extent=ext, interpolation="nearest")
ax.axis("off")
# soft vignette
fade = fig.add_axes([0, 0, 1, 1], zorder=1); fade.axis("off")
yy, xx = np.mgrid[-1:1:540j, -1:1:960j]
r = np.sqrt((xx / 1.05) ** 2 + (yy / 1.0) ** 2)
ov = np.zeros((540, 960, 4)); ov[..., :3] = [7 / 255, 11 / 255, 20 / 255]
ov[..., 3] = np.clip((r - 0.75) / 0.6, 0, 1) ** 1.5 * 0.85
fade.imshow(ov, aspect="auto", extent=(0, 1, 0, 1)); fade.set_xlim(0, 1); fade.set_ylim(0, 1)
fig.savefig("/Users/janniskoberg/PycharmProjects/flood-modeling/docs/pitch/ahr_flood_clean.png", dpi=100,
            facecolor=fig.get_facecolor())
print("ok")
