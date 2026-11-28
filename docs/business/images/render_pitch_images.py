"""Render 16:9 pitch / gallery images for Rivision from existing simulation results (read-only on the repo)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.collections import LineCollection
from matplotlib.colors import LightSource, LinearSegmentedColormap, Normalize, PowerNorm, to_rgb
from rasterio.features import rasterize
from rasterio.warp import transform, transform_geom
from scipy.ndimage import gaussian_filter

ROOT = Path("/Users/janniskoberg/PycharmProjects/flood-modeling")
OUT = ROOT / "docs/business/images"
OUT.mkdir(parents=True, exist_ok=True)
RUN = ROOT / "results/ahr_dgm1_20m_2021/q0950"
DEM10 = ROOT / "data/ahr/ahr_dgm1_10m.tif"
EMS = ROOT / "data/ahr/emsr517/EMSR517_AOI15_GRA_MONIT01_r1_RTP01_v3"

BG = "#07121a"
INK = "#eaf3f7"
MUTED = "#9bb0bb"
DIM = "#5f7682"
HOT = "#ff6a3d"
AMBER = "#ffc23d"
W, H, DPI = 19.2, 10.8, 100
TITLE = "Avenir Next Demi Bold"
BODY = "Avenir Next"
MED = "Avenir Next Medium"
ATTR = ("Terrain: DGM1 © GeoBasis-DE / LVermGeoRP, dl-de/by-2-0 · Land cover: ESA WorldCover (CC BY 4.0) · "
        "Reference: © European Union, Copernicus EMS (EMSR517)")

WATER = LinearSegmentedColormap.from_list("water", ["#0f4fb0", "#2a8ff0", "#73d3ff", "#e6fbff"])
ARRIVE = LinearSegmentedColormap.from_list("arrive", ["#fff1a8", "#ffb347", "#ff6a3d", "#d6336c", "#7b2fbf", "#3a2a8c"])

# ---------- data ----------
with rasterio.open(DEM10) as s:
    z = s.read(1).astype(float)
    z[z == s.nodata] = np.nan
    NODATA10 = np.isnan(z)
    b = s.bounds
    EXT10 = (b.left, b.right, b.bottom, b.top)
from scipy.ndimage import distance_transform_edt
_idx = distance_transform_edt(np.isnan(z), return_distances=False, return_indices=True)
z = z[tuple(_idx)]  # fill the small no-data corner with the nearest terrain
hs = LightSource(azdeg=315, altdeg=35).hillshade(z, vert_exag=2.5, dx=10, dy=10)
hs[NODATA10] = gaussian_filter(np.where(NODATA10, np.nanmean(hs[~NODATA10]), hs), 30)[NODATA10]
zn = (z - z.min()) / (z.max() - z.min())
dark, light = np.array(to_rgb("#08151d")), np.array(to_rgb("#4d6b7c"))
TERRAIN = dark + (light - dark) * (0.85 * hs ** 1.4 + 0.15 * zn)[..., None]
TERRAIN = np.clip(TERRAIN, 0, 1)

with rasterio.open(RUN / "max_depth.tif") as s:
    depth = s.read(1).astype(float)
    depth[depth == s.nodata] = 0
    b = s.bounds
    EXT20 = (b.left, b.right, b.bottom, b.top)
    T20, SHAPE, CRS = s.transform, s.shape, s.crs
with rasterio.open(RUN / "arrival_time_min.tif") as s:
    arrival = s.read(1).astype(float)
WET = depth > 0.1


def lonlat(pairs):
    xs, ys = transform("EPSG:4326", "EPSG:25832", [p[0] for p in pairs], [p[1] for p in pairs])
    return list(zip(xs, ys))


PLACES = dict(zip(["Altenahr", "Ahrweiler", "Bad Neuenahr", "Sinzig"],
                  lonlat([(6.9917, 50.5167), (7.0928, 50.5414), (7.1133, 50.5447), (7.2464, 50.5444)])))


def ems(name):
    return json.loads(next(EMS.glob(f"*{name}*.json")).read_text())["features"]


def to_utm(geom):
    return transform_geom("EPSG:4326", CRS, geom)


# ---------- drawing helpers ----------
def new_fig():
    fig = plt.figure(figsize=(W, H), dpi=DPI, facecolor=BG)
    return fig


def map_axes(fig, rect, xlim, ylim):
    ax = fig.add_axes(rect)
    ax.set_facecolor(BG)
    ax.imshow(TERRAIN, extent=EXT10, interpolation="bilinear", zorder=0)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    return ax


def glow(ax, mask, color="#38b6ff", sigma=3.0, strength=0.55):
    g = gaussian_filter(mask.astype(float), sigma)
    rgba = np.zeros(mask.shape + (4,))
    rgba[..., :3] = to_rgb(color)
    rgba[..., 3] = np.clip(g * strength, 0, 1)
    ax.imshow(rgba, extent=EXT20, interpolation="bilinear", zorder=1)


def water(ax, alpha=0.95, interp="nearest"):
    rgba = WATER(PowerNorm(0.55, vmin=0.1, vmax=6)(np.clip(depth, 0.1, 6)))
    rgba[..., 3] = np.where(WET, alpha, 0)
    ax.imshow(rgba, extent=EXT20, interpolation=interp, zorder=2)


def places(ax, names, size=15, dy=420):
    for n in names:
        x, y = PLACES[n]
        ax.plot(x, y, "o", ms=5, color=INK, mec=BG, mew=1.2, zorder=6)
        ax.text(x, y + dy, n, color=INK, fontsize=size, family=MED, ha="center", va="bottom", zorder=6,
                path_effects=[matplotlib.patheffects.withStroke(linewidth=4, foreground=BG)])


def scrim(fig, top=True, height=0.34, alpha=0.92):
    ax = fig.add_axes([0, 1 - height if top else 0, 1, height], zorder=5)
    grad = np.linspace(1, 0, 256) if top else np.linspace(0, 1, 256)
    rgba = np.zeros((256, 1, 4))
    rgba[..., :3] = to_rgb(BG)
    rgba[..., 3] = (grad ** 1.6 * alpha)[:, None]
    ax.imshow(rgba, aspect="auto", extent=(0, 1, 0, 1))
    ax.axis("off")


def colorbar(fig, rect, cmap, norm, ticks, labels, title):
    cax = fig.add_axes(rect, zorder=8)
    grad = np.linspace(norm.vmin, norm.vmax, 512)[None, :]
    cax.imshow(cmap(norm(grad)), aspect="auto", extent=(norm.vmin, norm.vmax, 0, 1))
    cax.set_yticks([])
    cax.set_xticks(ticks)
    cax.set_xticklabels(labels, color=MUTED, fontsize=12, family=BODY)
    cax.tick_params(length=0, pad=6)
    for sp in cax.spines.values():
        sp.set_visible(False)
    cax.set_title(title, color=MUTED, fontsize=13, family=MED, loc="left", pad=8)


def footer(fig, left, right=ATTR):
    fig.text(0.03, 0.040, left, color=MUTED, fontsize=13, family=BODY, zorder=9)
    fig.text(0.03, 0.016, right, color=DIM, fontsize=9.5, family=BODY, zorder=9)


def brand(fig, x=0.97, y=0.93):
    fig.text(x, y, "RIVISION", color=INK, fontsize=15, family=TITLE, ha="right", va="center", zorder=9,
             alpha=0.85)


import matplotlib.patheffects  # noqa: E402

FULL_RECT = [0, 0.07, 1, 0.765]
XLIM_FULL = (EXT20[0], EXT20[1])
YLIM_FULL = (EXT20[2], EXT20[3])


# ---------- 1. hero ----------
def hero():
    fig = new_fig()
    ax = map_axes(fig, FULL_RECT, XLIM_FULL, YLIM_FULL)
    glow(ax, WET, sigma=4, strength=0.7)
    water(ax)
    places(ax, ["Altenahr", "Ahrweiler", "Bad Neuenahr", "Sinzig"])
    fig.text(0.03, 0.925, "Rivision", color=INK, fontsize=78, family=TITLE, va="center")
    fig.text(0.03, 0.862, "Where the water goes. When it arrives. Which roads stay safe.",
             color=MUTED, fontsize=27, family=BODY, va="center")
    colorbar(fig, [0.70, 0.895, 0.26, 0.016], WATER, PowerNorm(0.55, vmin=0.1, vmax=6),
             [0.1, 1, 2, 4, 6], ["0.1", "1", "2", "4", "6+ m"], "Maximum water depth")
    footer(fig, "Simulated flood, Ahr valley · peak discharge 950 m³/s (July 2021 scenario) · 20 m grid")
    fig.savefig(OUT / "01_hero.png", facecolor=BG)
    plt.close(fig)


# ---------- 2. arrival time ----------
def arrival_map():
    fig = new_fig()
    ax = map_axes(fig, FULL_RECT, XLIM_FULL, YLIM_FULL)
    hours = arrival / 60.0
    m = WET & (arrival >= 0)
    glow(ax, m, color="#ff8a4d", sigma=4, strength=0.45)
    norm = Normalize(0, 16)
    rgba = ARRIVE(norm(np.clip(hours, 0, 16)))
    rgba[..., 3] = np.where(m, 0.96, 0)
    ax.imshow(rgba, extent=EXT20, interpolation="nearest", zorder=2)
    places(ax, ["Altenahr", "Ahrweiler", "Bad Neuenahr", "Sinzig"])
    fig.text(0.03, 0.925, "When the water arrives", color=INK, fontsize=64, family=TITLE, va="center")
    fig.text(0.03, 0.862, "Hours until each street floods, from the start of the flood wave at Altenahr.",
             color=MUTED, fontsize=24, family=BODY, va="center")
    colorbar(fig, [0.70, 0.895, 0.26, 0.016], ARRIVE, norm, [0, 4, 8, 12, 16], ["0 h", "4", "8", "12", "16 h"],
             "Water arrives after")
    footer(fig, "Simulated arrival of 10 cm water depth · Ahr valley · peak discharge 950 m³/s · 20 m grid")
    fig.savefig(OUT / "02_arrival_time.png", facecolor=BG)
    plt.close(fig)


# ---------- 3. roads under water ----------
def densify(coords, step=10.0):
    pts = [coords[0]]
    for (x0, y0), (x1, y1) in zip(coords[:-1], coords[1:]):
        n = max(int(np.hypot(x1 - x0, y1 - y0) / step), 1)
        for k in range(1, n + 1):
            pts.append((x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n))
    return np.array(pts)


def road_segments():
    inv = ~T20
    wet_segs, dry_segs, wet_w, dry_w = [], [], [], []
    width = {"21120": 2.6, "2111-": 2.8, "21121": 2.2, "21122": 1.4, "21124": 0.8}
    for f in ems("transportationL"):
        p = f["properties"]
        if not str(p.get("obj_type", "")).startswith(("211", "214")):
            continue
        w = next((v for k, v in width.items() if str(p.get("info", "")).startswith(k)), 1.2)
        g = to_utm(f["geometry"])
        lines = g["coordinates"] if g["type"] == "MultiLineString" else [g["coordinates"]]
        for line in lines:
            if len(line) < 2:
                continue
            pts = densify([tuple(c[:2]) for c in line])
            cols, rows = inv * (pts[:, 0], pts[:, 1])
            r = np.clip(rows.astype(int), 0, SHAPE[0] - 1)
            c = np.clip(cols.astype(int), 0, SHAPE[1] - 1)
            wet = depth[r, c] > 0.1
            for i in range(len(pts) - 1):
                seg = [pts[i], pts[i + 1]]
                if wet[i] or wet[i + 1]:
                    wet_segs.append(seg); wet_w.append(w)
                else:
                    dry_segs.append(seg); dry_w.append(w)
    return wet_segs, dry_segs, np.array(wet_w), np.array(dry_w)


def window(center, width_m):
    cx, cy = center
    h = width_m * 9 / 16
    return (cx - width_m / 2, cx + width_m / 2), (cy - h / 2, cy + h / 2)


def roads():
    cx = (PLACES["Ahrweiler"][0] + PLACES["Bad Neuenahr"][0]) / 2 + 400
    cy = (PLACES["Ahrweiler"][1] + PLACES["Bad Neuenahr"][1]) / 2 - 150
    xlim, ylim = window((cx, cy), 6200)
    fig = new_fig()
    ax = map_axes(fig, [0, 0, 1, 1], xlim, ylim)
    water(ax, alpha=0.55, interp="bilinear")
    wet, dry, ww, dw = road_segments()
    ax.add_collection(LineCollection(dry, colors=[(*to_rgb("#b9cbd4"), 0.38)], linewidths=dw * 0.8, zorder=3,
                                     capstyle="round"))
    ax.add_collection(LineCollection(wet, colors=[(*to_rgb(HOT), 0.35)], linewidths=ww * 3.2, zorder=4,
                                     capstyle="round"))
    ax.add_collection(LineCollection(wet, colors=HOT, linewidths=ww * 1.25, zorder=5, capstyle="round"))
    places(ax, ["Ahrweiler", "Bad Neuenahr"], size=17, dy=160)
    scrim(fig, top=True, height=0.36)
    scrim(fig, top=False, height=0.12, alpha=0.85)
    fig.text(0.03, 0.905, "Which roads go under", color=INK, fontsize=64, family=TITLE, va="center", zorder=9)
    fig.text(0.03, 0.83, "Streets inside the simulated flood, for closures and safe routes for rescue crews.",
             color=MUTED, fontsize=24, family=BODY, va="center", zorder=9)
    lx, ly = 0.70, 0.905
    lg = fig.add_axes([lx, ly - 0.05, 0.27, 0.07], zorder=9)
    lg.axis("off"); lg.set_xlim(0, 1); lg.set_ylim(0, 1)
    lg.plot([0, 0.08], [0.72, 0.72], color=HOT, lw=4, solid_capstyle="round")
    lg.text(0.11, 0.72, "Road under water", color=INK, fontsize=15, family=MED, va="center")
    lg.plot([0, 0.08], [0.22, 0.22], color="#b9cbd4", lw=2.5, alpha=0.6, solid_capstyle="round")
    lg.text(0.11, 0.22, "Road stays dry", color=MUTED, fontsize=15, family=MED, va="center")
    footer(fig, "Bad Neuenahr-Ahrweiler · simulated flood, peak 950 m³/s · road network from Copernicus EMS EMSR517")
    fig.savefig(OUT / "03_roads_under_water.png", facecolor=BG)
    plt.close(fig)


# ---------- 4. validation ----------
def validation():
    def burn(feats, keep=None):
        geoms = [to_utm(f["geometry"]) for f in feats if keep is None or keep(f["properties"])]
        return rasterize(geoms, out_shape=SHAPE, transform=T20).astype(bool) if geoms else np.zeros(SHAPE, bool)

    aoi = burn(ems("areaOfInterestA"))
    obs = burn(ems("observedEventA")) | burn(ems("hydrographyA"), keep=lambda p: "River" in str(p.get("obj_type")))
    sim = WET
    tp = (sim & obs & aoi).sum(); fp = (sim & ~obs & aoi).sum(); fn = (~sim & obs & aoi).sum()
    csi, hit = tp / (tp + fp + fn), tp / (tp + fn)
    print(f"validation check: CSI {csi:.3f}, hit rate {hit:.3f}")

    fig = new_fig()
    ax = map_axes(fig, FULL_RECT, XLIM_FULL, YLIM_FULL)
    # observed (Copernicus EMS) extent as amber fill under the simulation, so misses show amber
    o = np.zeros(SHAPE + (4,)); o[..., :3] = to_rgb(AMBER); o[..., 3] = np.where(obs & aoi, 0.9, 0)
    ax.imshow(o, extent=EXT20, interpolation="nearest", zorder=2)
    s_ = np.zeros(SHAPE + (4,)); s_[..., :3] = to_rgb("#2f9bf0"); s_[..., 3] = np.where(sim, 0.85, 0)
    ax.imshow(s_, extent=EXT20, interpolation="nearest", zorder=3)
    ax.contour(aoi.astype(float), levels=[0.5], extent=EXT20, origin="upper", colors=[MUTED], linewidths=1.2,
               linestyles="--", zorder=4)
    pts = [to_utm(f["geometry"])["coordinates"] for f in ems("builtUpP")
           if f["properties"].get("damage_gra") == "Destroyed"]
    pts = np.array([p[:2] for p in pts])
    print("destroyed buildings drawn:", len(pts))
    ax.scatter(pts[:, 0], pts[:, 1], s=14, color="#ff3b3b", edgecolors=BG, linewidths=0.4, zorder=5)
    fig.text(0.03, 0.925, "Checked against what really happened", color=INK, fontsize=60, family=TITLE,
             va="center", zorder=9)
    fig.text(0.03, 0.862, "Our simulation of July 2021 next to the flood mapped by Copernicus EMS.",
             color=MUTED, fontsize=24, family=BODY, va="center", zorder=9)
    stroke = [matplotlib.patheffects.withStroke(linewidth=5, foreground=BG)]
    fig.text(0.03, 0.745, f"CSI {csi:.2f}", color=INK, fontsize=46, family=TITLE, va="center", zorder=9,
             path_effects=stroke)
    fig.text(0.03, 0.685, f"{hit * 100:.0f} % of the mapped flood area found", color=INK, fontsize=22,
             family=MED, va="center", zorder=9, path_effects=stroke)
    fig.text(0.03, 0.648, "CSI = overlap of simulated and mapped flood, 1 is a perfect match", color=MUTED,
             fontsize=15, family=BODY, va="center", zorder=9, path_effects=[matplotlib.patheffects.withStroke(linewidth=3, foreground=BG)])
    lg = fig.add_axes([0.66, 0.10, 0.32, 0.20], zorder=9)
    lg.set_xlim(0, 1); lg.set_ylim(0, 1)
    lg.set_facecolor((*to_rgb(BG), 0.78)); lg.set_xticks([]); lg.set_yticks([])
    for sp in lg.spines.values():
        sp.set_visible(False)
    items = [("#2f9bf0", "Rivision simulation", "s"), (AMBER, "Flooded per Copernicus EMS, missed by us", "s"),
             ("#ff3b3b", "Building rated destroyed by Copernicus EMS", "o"), (MUTED, "Copernicus EMS mapping area", "--")]
    for i, (c, t, mk) in enumerate(items):
        yy = 0.83 - i * 0.22
        if mk == "--":
            lg.plot([0.025, 0.075], [yy, yy], ls="--", color=c, lw=1.5)
        else:
            lg.plot(0.05, yy, mk, ms=13 if mk == "s" else 8, color=c)
        lg.text(0.11, yy, t, color=INK, fontsize=15, family=MED, va="center")
    footer(fig, "Ahr valley · simulated peak discharge 950 m³/s · scores computed inside the EMS mapping area (20 m grid)")
    fig.savefig(OUT / "04_validation.png", facecolor=BG)
    plt.close(fig)


# ---------- 5. discharge ----------
def discharge():
    fig = new_fig()
    fig.text(0.06, 0.84, "The Ahr carried 3 to 5 times", color=INK, fontsize=62, family=TITLE, va="center")
    fig.text(0.06, 0.74, "its 100-year flood.", color=INK, fontsize=62, family=TITLE, va="center")
    ax = fig.add_axes([0.2, 0.2, 0.74, 0.38])
    ax.set_facecolor(BG)
    ax.set_xlim(0, 1200); ax.set_ylim(-0.6, 1.6)
    ax.barh(1, 241, height=0.5, color="#5f7682")
    ax.barh(0, 400, left=750, height=0.5, color="#2a8ff0")
    ax.plot([950, 950], [-0.36, 0.36], color=INK, lw=3)
    ax.text(950, 0.42, "our demo scenario: 950", color=INK, fontsize=15, family=MED, ha="center", va="bottom")
    ax.text(241 + 18, 1, "241", color=INK, fontsize=30, family=TITLE, va="center")
    ax.text(750 - 18, 0, "750–1150", color=INK, fontsize=30, family=TITLE, va="center", ha="right")
    ax.set_yticks([1, 0])
    ax.set_yticklabels(["100-year flood", "July 2021"], color=INK, fontsize=22, family=MED)
    ax.set_xticks([0, 300, 600, 900, 1200])
    ax.set_xticklabels(["0", "300", "600", "900", "1200 m³/s"], color=MUTED, fontsize=15, family=BODY)
    ax.tick_params(length=0, pad=10)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.grid(axis="x", color="#1d2f3a", lw=1)
    ax.set_axisbelow(True)
    fig.text(0.06, 0.08, "Peak discharge of the Ahr at Altenahr. The gauge was destroyed, so 2021 is a range of "
             "reconstructions.", color=MUTED, fontsize=16, family=BODY)
    brand(fig, y=0.08)
    fig.savefig(OUT / "05_discharge.png", facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    which = sys.argv[1:] or ["hero", "arrival_map", "roads", "validation", "discharge"]
    for w in which:
        globals()[w]()
        print("done", w)
