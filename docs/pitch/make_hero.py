"""Pitch image (1920x1080) from a finished backend bbox job. Run from the flood-modeling folder."""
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
# whole width of the rectangle, flood corridor centred between subtitle and cards
x_lo, x_hi = ext[0] - 0.01 * (ext[1] - ext[0]), ext[1] + 0.035 * (ext[1] - ext[0])
Hm = (x_hi - x_lo) * H / W
(_, ), (yc,) = warp("EPSG:4326", crs, [7.1], [50.5325])
ax.set_xlim(x_lo, x_hi); ax.set_ylim(yc - 0.47 * Hm, yc + 0.53 * Hm)
ax.imshow(bg, extent=ext, interpolation="bilinear")
ax.imshow(grgba, extent=ext, interpolation="bilinear")
ax.imshow(rgba, extent=ext, interpolation="nearest")
ax.axis("off")
# soft fade into the background at the top (title) and bottom (cards)
fade = fig.add_axes([0, 0, 1, 1], zorder=1); fade.axis("off")
yy = np.linspace(1, 0, 400)[:, None]
xx = np.linspace(0, 1, 800)[None, :]
fl = (ext[0] - x_lo) / (x_hi - x_lo); fr = (ext[1] - x_lo) / (x_hi - x_lo)        # map edges in figure x
av = np.clip(np.maximum((yy - 0.70) / 0.12, (0.24 - yy) / 0.12), 0, 1)
ah = np.clip(np.maximum((fl + 0.06 - xx) / 0.06, (xx - (fr - 0.06)) / 0.06), 0, 1)
alpha = np.maximum(av, ah) ** 1.3
ov = np.zeros((400, 800, 4)); ov[..., :3] = [7 / 255, 11 / 255, 20 / 255]; ov[..., 3] = alpha
fade.imshow(ov, aspect="auto", extent=(0, 1, 0, 1)); fade.set_xlim(0, 1); fade.set_ylim(0, 1)
lab = fig.add_axes([0, 0, 1, 1], zorder=2); lab.set_xlim(ax.get_xlim()); lab.set_ylim(ax.get_ylim())
lab.axis("off"); lab.patch.set_alpha(0); ax = lab                                    # labels above the fade

# villages along the river
places = {p[0]: (p[3], p[4]) for p in json.load(open("docs/pitch/places_ahr.json"))}
show = {"Mayschoß": (0, 1), "Rech": (0, -1), "Dernau": (0, 1), "Walporzheim": (0, -1),
        "Bad Neuenahr-Ahrweiler": (0, 1), "Heimersheim": (0, -1), "Bad Bodendorf": (0, 1), "Sinzig": (-1, -1)}
for name, (ox, oy) in show.items():
    lon, lat = places[name]
    (x,), (y,) = warp("EPSG:4326", crs, [lon], [lat])
    big = name in ("Bad Neuenahr-Ahrweiler", "Sinzig")
    ax.plot(x, y, "o", ms=6 if big else 4, color="white", mec="#070b14", mew=1.2, zorder=5)
    ax.annotate(name, (x, y), xytext=(0, 13 * oy), textcoords="offset points", ha="right" if ox < 0 else "center",
                va="bottom" if oy > 0 else "top", color="white", fontsize=17 if big else 13,
                fontweight="bold" if big else "normal", zorder=6,
                path_effects=[pe.withStroke(linewidth=4, foreground="#070b14")])

# flow arrow at the inflow
(x0,), (y0,) = warp("EPSG:4326", crs, [7.0005], [50.5195])
ax.annotate("950 m³/s in", (x0 + 150, y0 + 150), xytext=(x0 + 1700, y0 + 2200), color="#7fe1ff", fontsize=16,
            ha="center", fontweight="bold", arrowprops=dict(arrowstyle="-|>", color="#7fe1ff", lw=2.2,
            connectionstyle="arc3,rad=0.15"), path_effects=[pe.withStroke(linewidth=4, foreground="#070b14")], zorder=7)

# title
fig.text(0.035, 0.90, "EFAS tells you how much water is coming.", color="#9fb3c8", fontsize=26)
fig.text(0.035, 0.825, "We show where it goes.", color="white", fontsize=50, fontweight="bold")
fig.text(0.035, 0.775, "Ahr valley, July 2021 flood scenario · drawn as a rectangle on the map, simulated on a laptop GPU",
         color="#9fb3c8", fontsize=16)

# stat cards
stats = [("9.2 km²", "flooded area"), ("27 km", "river found automatically"), ("139 s", "rectangle to flood map"),
         ("CSI 0.59", "validated vs. Copernicus EMS")]
for i, (big, small) in enumerate(stats):
    x = 0.035 + i * 0.20
    fig.patches.append(matplotlib.patches.FancyBboxPatch((x, 0.055), 0.18, 0.11, boxstyle="round,pad=0.004,rounding_size=0.012",
                       transform=fig.transFigure, fc="#0f1a2b", ec="#1f3b5c", lw=1.2, alpha=0.92))
    fig.text(x + 0.012, 0.115, big, color="white", fontsize=28, fontweight="bold")
    fig.text(x + 0.012, 0.075, small, color="#8fb8d8", fontsize=13)

# legend
lx = 0.845
fig.text(lx, 0.155, "max. water depth", color="#9fb3c8", fontsize=12)
cax = fig.add_axes([lx, 0.115, 0.12, 0.025], zorder=3); cax.imshow(np.linspace(0, 1, 256)[None], cmap=cmap, aspect="auto")
cax.set_xticks([0, 255 * np.log1p(1) / np.log1p(6), 255]); cax.set_xticklabels(["0.1 m", "1 m", "6 m+"], color="#9fb3c8", fontsize=11)
cax.set_yticks([]); [s.set_visible(False) for s in cax.spines.values()]; cax.tick_params(length=0)
fig.text(0.965, 0.018, "Terrain: ©GeoBasis-DE / LVermGeoRP2026, dl-de/by-2-0 · Land cover: ESA WorldCover 2021 (CC BY 4.0) · "
         "River: © OpenStreetMap contributors · Validation: Copernicus EMS EMSR517", color="#56708a", fontsize=9.5, ha="right")
fig.savefig("/Users/janniskoberg/PycharmProjects/flood-modeling/docs/pitch/ahr_flood_hero.png", dpi=100, facecolor=fig.get_facecolor())
print("ok")
