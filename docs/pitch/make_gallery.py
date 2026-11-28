"""Text-free pitch images (1920x1080) from a finished backend bbox job. Run from the flood-modeling folder:

    .venv/bin/python docs/pitch/make_gallery.py [job folder]

Writes into docs/pitch/:
  ahr_heightmap.png     elevation (DGM1) with hillshade
  ahr_3d.png            3D view of the valley with the flood
  ahr_landcover.png     ESA WorldCover land cover (roughness input)
  ahr_arrival.png       when the water arrives (bright = early, dark = late)
"""
import sys

import matplotlib
import numpy as np
import rasterio

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

JOB = sys.argv[1] if len(sys.argv) > 1 else "/Users/janniskoberg/PycharmProjects/flood-backend/results/66f02a16d921"
OUT = "docs/pitch"
BG = "#070b14"
W, H = 19.2, 10.8


def read(path):
    with rasterio.open(path) as s:
        a = s.read(1).astype(float)
        if s.nodata is not None:
            a[a == s.nodata] = np.nan
        return a, s.transform


z, T = read(f"{JOB}/input/dem.tif")
d, _ = read(f"{JOB}/ui/max_depth.tif")
arr, _ = read(f"{JOB}/ui/arrival_time_min.tif")
ny, nx = z.shape
dx = T.a
EXT = (T.c, T.c + nx * dx, T.f - ny * dx, T.f)
zf = np.where(np.isfinite(z), z, np.nanmean(z))


def hillshade(zz, exag=2.2, az=315, alt=40):
    gy, gx = np.gradient(zz, dx)
    slope = np.arctan(exag * np.hypot(gx, gy))
    asp = np.arctan2(-gx, gy)
    a, b = np.radians(az), np.radians(alt)
    return np.clip(np.sin(b) * np.cos(slope) + np.cos(b) * np.sin(slope) * np.cos(a - asp), 0, 1)


HS = hillshade(zf)
WET = d > 0.1
ELEV = LinearSegmentedColormap.from_list("elev", ["#0b2a3a", "#1f5c5a", "#5f8f5a", "#b9b46a", "#d9a46b",
                                                  "#e9d8c4", "#ffffff"])
FLOOD = LinearSegmentedColormap.from_list("flood", ["#b8f3ff", "#3fc8ff", "#1677ff", "#2a2fd6"])


def frame():
    """Full-bleed 16:9 figure on the terrain (same crop as make_clean.py) with a soft vignette on top."""
    fig = plt.figure(figsize=(W, H), dpi=100, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    inset = 2 * dx
    hm = (EXT[3] - EXT[2]) - 2 * inset
    x_lo = EXT[0] + 600
    ax.set_xlim(x_lo, x_lo + hm * W / H)
    ax.set_ylim(EXT[2] + inset, EXT[3] - inset)
    return fig, ax


def vignette(fig, strength=0.85):
    v = fig.add_axes([0, 0, 1, 1], zorder=1)
    v.axis("off")
    yy, xx = np.mgrid[-1:1:540j, -1:1:960j]
    r = np.sqrt((xx / 1.05) ** 2 + yy ** 2)
    ov = np.zeros((540, 960, 4))
    ov[..., :3] = [7 / 255, 11 / 255, 20 / 255]
    ov[..., 3] = np.clip((r - 0.75) / 0.6, 0, 1) ** 1.5 * strength
    v.imshow(ov, aspect="auto", extent=(0, 1, 0, 1))
    v.set_xlim(0, 1)
    v.set_ylim(0, 1)


def save(fig, name):
    fig.savefig(f"{OUT}/{name}", dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"{OUT}/{name}")


def shade(rgb, hs, k=0.65):
    """Multiply colours with the hillshade (k = how much relief shows)."""
    return np.clip(rgb * ((1 - k) + k * hs[..., None] * 1.35), 0, 1)


# ------------------------------------------------------------------ 1 heightmap
def heightmap():
    fig, ax = frame()
    lo, hi = np.nanpercentile(z, [1, 99.5])
    rgb = ELEV(np.clip((zf - lo) / (hi - lo), 0, 1))[..., :3]
    ax.imshow(shade(rgb, HS, 0.7), extent=EXT, interpolation="bilinear")
    vignette(fig, 0.7)
    save(fig, "ahr_heightmap.png")


# ------------------------------------------------------------------ 2 3D view
def view3d():
    # the most dramatic part: Dernau - Walporzheim - Bad Neuenahr-Ahrweiler
    from rasterio.warp import transform as warp
    (x0, x1), (y0, y1) = warp("EPSG:4326", "EPSG:25832", [7.025, 7.135], [50.515, 50.562])
    c0, c1 = int((x0 - EXT[0]) / dx), int((x1 - EXT[0]) / dx)
    r0, r1 = int((EXT[3] - y1) / dx), int((EXT[3] - y0) / dx)
    s = 1                                                     # 20 m mesh
    zz = zf[r0:r1:s, c0:c1:s]
    dd = np.nan_to_num(d[r0:r1:s, c0:c1:s])
    hs = hillshade(zz, exag=1.0, az=300, alt=35)
    lo, hi = np.nanpercentile(zz, [1, 99.5])
    base = ELEV(np.clip((zz - lo) / (hi - lo), 0, 1))[..., :3] * 0.8
    base = shade(base, hs, 0.8)
    water = FLOOD(np.clip(np.log1p(dd) / np.log1p(6), 0, 1))[..., :3]
    wet = dd > 0.1
    col = np.where(wet[..., None], 0.25 * base + 0.75 * water, base)
    surf = np.where(wet, zz + dd, zz)                         # water surface on top of the terrain
    yy, xx = np.mgrid[0:zz.shape[0], 0:zz.shape[1]]
    fig = plt.figure(figsize=(W, H), dpi=100, facecolor=BG)
    ax = fig.add_axes([-0.35, -0.55, 1.7, 2.0], projection="3d")
    ax.set_facecolor(BG)
    ax.plot_surface(xx * s * dx, -yy * s * dx, surf, facecolors=np.clip(col, 0, 1), rstride=1, cstride=1,
                    linewidth=0, antialiased=False, shade=False)
    ax.set_box_aspect((zz.shape[1], zz.shape[0], (np.nanmax(zz) - np.nanmin(zz)) / (s * dx) * 2.5))
    ax.view_init(elev=32, azim=-58)
    ax.set_axis_off()
    vignette(fig, 0.6)
    save(fig, "ahr_3d.png")


# ------------------------------------------------------------------ 3 land cover
def landcover():
    lc, lt = read(f"{JOB}/input/worldcover.tif")
    f = int(round(dx / abs(lt.a)))
    colors = {10: "#1d6b35", 20: "#c99a2e", 30: "#9bcf5a", 40: "#e7b9e3", 50: "#ff4b4b", 60: "#a7a7a7",
              80: "#2f7fe0", 90: "#21a3a8"}
    lut = np.zeros((256, 3))
    for k, c in colors.items():
        lut[k] = matplotlib.colors.to_rgb(c)
    rgb = lut[np.nan_to_num(lc).astype(int).clip(0, 255)]
    hs = np.repeat(np.repeat(HS, f, 0), f, 1)[:rgb.shape[0], :rgb.shape[1]]
    fig, ax = frame()
    le = (lt.c, lt.c + rgb.shape[1] * lt.a, lt.f + rgb.shape[0] * lt.e, lt.f)
    ax.imshow(shade(rgb * 0.85, hs, 0.55), extent=le, interpolation="nearest")
    vignette(fig, 0.7)
    save(fig, "ahr_landcover.png")


# ------------------------------------------------------------------ 4 arrival time
def arrival():
    fig, ax = frame()
    base = HS * 0.22 + 0.08
    ax.imshow(np.dstack([base * 0.75, base * 0.85, base * 1.05]).clip(0, 1), extent=EXT, interpolation="bilinear")
    a = np.where(WET & np.isfinite(arr), arr, np.nan)
    lo, hi = np.nanpercentile(a, [2, 98])
    cm = LinearSegmentedColormap.from_list("arr", ["#fff6c2", "#ffc14d", "#ff6a3d", "#d6246e", "#6b1f8f", "#2a1b5e"])
    rgba = cm(np.clip((a - lo) / (hi - lo), 0, 1))
    rgba[..., 3] = np.where(np.isfinite(a), 0.95, 0)
    glow = gaussian_filter(WET.astype(float), 6)
    g = np.zeros((ny, nx, 4))
    g[..., :3] = [1.0, 0.55, 0.3]
    g[..., 3] = 0.45 * glow / glow.max()
    ax.imshow(g, extent=EXT, interpolation="bilinear")
    ax.imshow(rgba, extent=EXT, interpolation="nearest")
    vignette(fig)
    save(fig, "ahr_arrival.png")


if __name__ == "__main__":
    heightmap()
    landcover()
    arrival()
    view3d()
