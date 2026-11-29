"""Two-page A4 project summary for Rivision, laid out with matplotlib (no extra packages)."""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
from PIL import Image

ROOT = Path("/Users/janniskoberg/PycharmProjects/flood-modeling")
IMG = ROOT / "docs/business/images/slides"
OUT_PDF = ROOT / "docs/business/Rivision_project_summary.pdf"
PREVIEW = Path(sys.argv[1]) if len(sys.argv) > 1 else None

W, H = 8.27, 11.69
ML, MR, MT, MB = 0.62, 0.62, 0.55, 0.55
CW = W - ML - MR
GAP = 0.28
COLW = (CW - GAP) / 2
INK, TEXT, MUTED, BLUE, ORANGE, LINE = "#10243A", "#33465A", "#5E6E7D", "#1565C0", "#D9531E", "#D3DEE7"

FAMILY = sys.argv[2] if len(sys.argv) > 2 else "Avenir Next"
if FAMILY == "Helvetica":
    matplotlib.rcParams["pdf.use14corefonts"] = True
else:
    matplotlib.rcParams["pdf.fonttype"] = 42
REG = FontProperties(family=FAMILY, weight="normal")
BOLD = FontProperties(family=FAMILY if FAMILY == "Helvetica" else "Avenir Next Demi Bold", weight="bold")


class Page:
    def __init__(self):
        self.fig = plt.figure(figsize=(W, H), dpi=72)
        self.fig.patch.set_facecolor("white")
        from matplotlib.backends.backend_agg import RendererAgg
        self.r = RendererAgg(int(W * 1000), int(H * 1000), 1000)

    def fx(self, x): return x / W
    def fy(self, y): return 1 - y / H

    def width(self, s, prop, size):
        p = prop.copy(); p.set_size(size)
        w, _, _ = self.r.get_text_width_height_descent(s, p, ismath=False)
        return w / 1000.0

    def text(self, x, y, s, size, prop=None, color=TEXT, ha="left"):
        p = (prop or REG).copy(); p.set_size(size)
        self.fig.text(self.fx(x), self.fy(y), s, fontproperties=p, color=color, ha=ha, va="top")

    def rich(self, x, y, s, size, width, color=TEXT, lead=1.4, indent=0.0, bold_color=INK):
        """Draw text with **bold** runs, wrapped to width (in). Returns new y."""
        tokens = []
        for i, part in enumerate(re.split(r"\*\*", s)):
            for w in part.split():
                tokens.append((w, i % 2 == 1))
        lh = size * lead / 72
        sp = self.width("x x", REG, size) - self.width("xx", REG, size)
        line, lw, first = [], 0.0, True
        lines = []
        for w, b in tokens:
            ww = self.width(w, BOLD if b else REG, size)
            avail = width - (0 if first else indent)
            if line and lw + sp + ww > avail:
                lines.append(line); line, lw, first = [], 0.0, False
                avail = width - indent
            line.append((w, b, ww)); lw += (sp if len(line) > 1 else 0) + ww
        if line:
            lines.append(line)
        for k, ln in enumerate(lines):
            cx = x + (0 if k == 0 else indent)
            for w, b, ww in ln:
                self.text(cx, y, w, size, BOLD if b else REG, bold_color if b else color)
                cx += ww + sp
            y += lh
        return y

    def heading(self, x, y, s, width):
        self.fig.add_artist(Rectangle((self.fx(x), self.fy(y + 0.02)), 0.22 / W, 0.035 / H,
                                      transform=self.fig.transFigure, color=BLUE, lw=0))
        self.text(x, y + 0.07, s.upper(), 8.6, BOLD, INK)
        return y + 0.07 + 0.2

    def bullets(self, x, y, items, size, width):
        for it in items:
            self.text(x, y, "•", size, BOLD, BLUE)
            y = self.rich(x + 0.13, y, it, size, width - 0.13) + 0.035
        return y

    def rule(self, y, x0=ML, x1=W - MR, color=LINE, lw=0.8):
        self.fig.add_artist(plt.Line2D([self.fx(x0), self.fx(x1)], [self.fy(y), self.fy(y)],
                                       transform=self.fig.transFigure, color=color, lw=lw))

    def image(self, path, x, y, w, crop_top=0.0, crop_bottom=0.0):
        im = Image.open(path).convert("RGB")
        a, b = int(im.height * crop_top), int(im.height * (1 - crop_bottom))
        im = im.crop((0, a, im.width, b))
        h = w * im.height / im.width
        ax = self.fig.add_axes([self.fx(x), self.fy(y + h), w / W, h / H])
        ax.imshow(im, interpolation="lanczos"); ax.axis("off")
        return y + h


BODY = 8.8
pages = []

# ---------------- page 1 ----------------
p = Page(); pages.append(p)
y = MT
p.text(ML, y, "RIVISION", 8.6, BOLD, BLUE)
p.text(W - MR, y, "Project summary · 1/2", 8.0, REG, MUTED, ha="right")
y += 0.22
p.text(ML, y, "Street-level flood intelligence for crisis staff", 21, BOLD, INK)
y += 0.42
y = p.rich(ML, y, "12th CASSINI Hackathon “EU Space for Peace and Resilience” · Challenge #2: Space-enabled crisis "
           "response and civil resilience · Team Rivision, Germany", 8.6, CW, color=MUTED)
y += 0.08
p.rule(y)
y += 0.14
stats = [("~5 ms", "per flood map from the machine-learning emulator"),
         ("~2 min", "for a full 2D physics run of the Ahr event on a laptop"),
         ("84 %", "of the real 2021 flood mapped by Copernicus EMS found"),
         ("90 km", "of roads found impassable at 950 m³/s, automatically")]
sw = (CW - 3 * 0.18) / 4
for i, (n, lab) in enumerate(stats):
    x = ML + i * (sw + 0.18)
    p.text(x, y, n, 17, BOLD, BLUE)
    p.rich(x, y + 0.32, lab, 7.8, sw, color=MUTED, lead=1.3)
y += 0.78
p.rule(y)
y += 0.16
y = p.image(IMG / "valley_depth.png", ML, y, CW, crop_top=0.13)
y += 0.05
y = p.rich(ML, y, "Simulated flood of the Ahr valley from Altenahr to Sinzig, July 2021 scenario (peak 950 m³/s, 20 m grid). "
           "Darker blue = deeper water. Terrain: DGM1 © GeoBasis-DE / LVermGeoRP, dl-de/by-2-0.", 7.4, CW, color=MUTED, lead=1.3)
top = y + 0.2

# left column
x, y = ML, top
y = p.heading(x, y, "The problem", COLW)
y = p.rich(x, y, "On 14 July 2021, 135 people died in the Ahr valley. Warnings were issued, but crisis staff had no picture "
           "of which streets and houses would be under water in the next hours. The peak discharge, reconstructed at "
           "roughly 750–1150 m³/s, was **three to five times the 100-year flood** of 241 m³/s. Static hazard maps show "
           "fixed scenarios, and this event was far outside them. Closures and evacuations had to be decided without "
           "a map.", BODY, COLW)
y += 0.16
y = p.heading(x, y, "Our solution", COLW)
y = p.rich(x, y, "Rivision turns a discharge forecast into a street-level flood picture for the crisis staff of a district. "
           "**EFAS tells you how much water is coming. Rivision tells you where it goes, when it arrives and which roads "
           "stay safe.**", BODY, COLW)
y += 0.06
y = p.bullets(x, y, [
    "**Flood extent and depth** every 15 minutes on a 20 m grid, plus the arrival time for every street.",
    "**Roads under water:** flooded, impassable (over 30 cm) and cut-off roads from OpenStreetMap, ready for closures.",
    "**Safe routes:** evacuation and rescue routes around the flooded area, computed with openrouteservice.",
    "**What-if in seconds:** sandbag lines, a dike breach or a bridge blocked by debris. In a test terrain, a blocked "
    "culvert raises the water in front of it from 0.88 m to 2.58 m.",
    "**Any region:** draw a rectangle on the map; terrain, river and land cover come from European open data.",
], BODY, COLW)
left_end = y

# right column
x, y = ML + COLW + GAP, top
y = p.heading(x, y, "How it works", COLW)
y = p.rich(x, y, "The core is a mass-conserving 2D flood model using the local-inertial scheme of Bates et al. (2010), the "
           "method behind LISFLOOD-FP. Our GPU version for Apple Silicon (MLX) simulates the full Ahr event "
           "(21 × 9 km, 20 m grid, 20 hours) in **about two minutes on a laptop,** and 200 scenarios in 7.6 minutes "
           "instead of 39 minutes on 8 CPU cores.", BODY, COLW)
y += 0.08
y = p.rich(x, y, "From these simulations we train a **machine-learning emulator** per region. It returns a new flood map "
           "in about 5 ms and reproduces the simulation with a CSI of 0.96 (mean depth error 13 cm). 97 % of its errors "
           "stay within its own ±2σ band, and it reports when a scenario lies outside its training range. The emulator "
           "answers what-if questions live; the physics model checks important decisions within minutes.", BODY, COLW)
y += 0.08
y = p.rich(x, y, "Scenarios are plain JSON files: inflow (a synthetic hydrograph or a CSV series such as an EFAS "
           "forecast), roughness and terrain changes. A FastAPI backend keeps each region on the server, runs "
           "simulations as jobs and answers emulator requests instantly; a Leaflet web map shows depths, roads and "
           "routes.", BODY, COLW)
y += 0.08
y = p.rich(x, y, "**Roads in numbers.** At 950 m³/s, Rivision marks 91.6 km of roads as flooded, 90.2 km as impassable "
           "and 20.2 km as cut off, out of 596 km of roads in the area.", BODY, COLW)
right_end = y
print("page 1 column ends (in):", round(left_end, 2), round(right_end, 2), "limit", H - MB)

# ---------------- page 2 ----------------
p = Page(); pages.append(p)
y = MT
p.text(ML, y, "RIVISION", 8.6, BOLD, BLUE)
p.text(W - MR, y, "Project summary · 2/2", 8.0, REG, MUTED, ha="right")
y += 0.24
p.text(ML, y, "Validated against the real 2021 flood", 15, BOLD, INK)
y += 0.36
y = p.image(IMG / "validation.png", ML, y, CW, crop_top=0.17)
y += 0.08
legend = [("#2B7FD0", "s", "Rivision simulation, 950 m³/s"), ("#F2B632", "s", "Flooded per Copernicus EMS, missed by us"),
          ("#C81E1E", "o", "Building destroyed (EMS)"), ("#5B6B77", "-", "EMS mapping area")]
lx = ML
for c, kind, lab in legend:
    if kind == "s":
        p.fig.add_artist(Rectangle((p.fx(lx), p.fy(y + 0.11)), 0.11 / W, 0.11 / H, transform=p.fig.transFigure, color=c, lw=0))
    elif kind == "o":
        p.fig.add_artist(matplotlib.patches.Ellipse((p.fx(lx + 0.055), p.fy(y + 0.055)), 0.08 / W, 0.08 / H,
                                                    transform=p.fig.transFigure, color=c, lw=0))
    else:
        p.fig.add_artist(plt.Line2D([p.fx(lx), p.fx(lx + 0.14)], [p.fy(y + 0.055)] * 2, transform=p.fig.transFigure,
                                    color=c, lw=1, ls="--"))
    p.text(lx + 0.18, y - 0.005, lab, 7.4, REG, MUTED)
    lx += 0.18 + p.width(lab, REG, 7.4) + 0.2
top = y + 0.36

x, y = ML, top
y = p.heading(x, y, "Validation", COLW)
y = p.rich(x, y, "We simulated July 2021 with peak discharges of 750, 950 and 1150 m³/s at Altenahr and compared the "
           "maximum flood extent with the flood mapped by the Copernicus Emergency Management Service (EMSR517, "
           "Bad Neuenahr-Ahrweiler). On the lidar terrain DGM1 at 20 m, the simulation reaches a **CSI of 0.58–0.59** "
           "and finds **82–86 % of the mapped flood area** (84 % at 950 m³/s). With the Europe-wide Copernicus DEM "
           "GLO-30 alone, CSI drops to 0.50–0.52, because a surface model counts trees and houses as terrain. A 10 m "
           "grid brings no gain over 20 m.", BODY, COLW)
y += 0.06
y = p.rich(x, y, "**Known gaps:** tributaries are not modelled yet, debris-blocked bridges are scenarios rather than "
           "predictions, and the lidar terrain is from 2024/25, after the flood.", BODY, COLW)
y += 0.16
y = p.heading(x, y, "EU space data", COLW)
y = p.bullets(x, y, [
    "**Copernicus EFAS:** discharge forecasts as model inflow (CSV import today, live connection planned).",
    "**Copernicus EMS Rapid Mapping (EMSR517):** the independent ground truth for validation.",
    "**Copernicus DEM GLO-30:** Europe-wide terrain where no national lidar model exists.",
    "**ESA WorldCover and Copernicus Land Monitoring Service:** land cover from Sentinel-1 and Sentinel-2, turned into "
    "hydraulic roughness.",
    "**Galileo (roadmap):** positions of responders and residents on the flood map, and the Emergency Warning "
    "Satellite Service for warnings when mobile networks fail.",
    "**Sentinel-1 (roadmap):** radar flood maps during an event to correct the forecast.",
], BODY, COLW)
left_end = y

x, y = ML + COLW + GAP, top
y = p.heading(x, y, "Business model", COLW)
y = p.rich(x, y, "**Customer:** districts and independent cities as local civil protection authorities, about 400 in "
           "Germany. The district buys Rivision for its region; fire brigade, THW, police and rescue services in the "
           "crisis staff all work on the same map.", BODY, COLW)
y += 0.07
y = p.rich(x, y, "**Revenue:** a one-off regional setup (model build and validation) plus an annual licence with updates "
           "and support. Prices will be set with the first pilot.", BODY, COLW)
y += 0.07
y = p.rich(x, y, "**Costs and scaling:** open EU space data, a laptop-class GPU per run and an automated region setup keep "
           "the cost per region low. Rhineland-Palatinate funds local flood-preparedness plans with up to 90 %.", BODY, COLW)
y += 0.07
y = p.rich(x, y, "**Landscape:** static hazard maps show fixed scenarios; gauge and EFAS forecasts give discharge, not "
           "streets; AI inundation engines are emerging, for example FloodWaive’s DeepWaive. Rivision focuses on the "
           "decision layer for the crisis staff: roads, routes and timing, validated on a real event.", BODY, COLW)
y += 0.16
y = p.heading(x, y, "Next steps", COLW)
y = p.rich(x, y, "A pilot with a district in the Ahr valley in a staff exercise; tributaries and bridge blockages; live "
           "EFAS forecasts and Galileo warnings.", BODY, COLW)
y += 0.16
y = p.heading(x, y, "Team and technology", COLW)
y = p.rich(x, y, "Three physics students: **Brom** (data acquisition, pitch, team coordinator), **lenihlrng** (frontend) "
           "and **CoMaE** (flood simulation, emulator, business model).", BODY, COLW)
y += 0.07
y = p.rich(x, y, "Python with NumPy, SciPy, Numba, rasterio/GDAL, MLX and scikit-learn; FastAPI and Uvicorn; Vite, Leaflet "
           "and georaster-layer-for-leaflet; openrouteservice with OpenStreetMap; sentinelhub for the Copernicus Data "
           "Space; Docker Compose. No special hardware: it runs on an Apple M1 Pro laptop. "
           "Code: github.com/Rivision-Cassini/flood-run", BODY, COLW)
right_end = y
print("page 2 column ends (in):", round(left_end, 2), round(right_end, 2), "limit", H - MB - 0.3)

p.rule(H - MB - 0.2)
p.rich(ML, H - MB - 0.14, "Data: DGM1 © GeoBasis-DE / LVermGeoRP (dl-de/by-2-0) · Copernicus DEM, EMS and EFAS © European Union, "
       "Copernicus · ESA WorldCover (CC BY 4.0) · © OpenStreetMap contributors (ODbL)", 7.0, CW, color=MUTED, lead=1.3)

with PdfPages(OUT_PDF) as pdf:
    for pg in pages:
        pdf.savefig(pg.fig)
if PREVIEW:
    for i, pg in enumerate(pages, 1):
        pg.fig.savefig(PREVIEW / f"summary_p{i}.png", dpi=110)
print("wrote", OUT_PDF)
