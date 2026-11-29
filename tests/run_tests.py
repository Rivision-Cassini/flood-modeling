"""Tests for flood_modeling on the three test rasters. Usage: python tests/run_tests.py [test_raster_folder] [output_folder]"""
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from flood_modeling import (load_dem, bathtub, LocalInertial, Inflow, constant, hydrograph,
                     edge_cells, export_for_ui, HAVE_MLX, LocalInertialGPU, simulate_gpu)

D = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "data" / "test_rasters")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "results")
OUT.mkdir(exist_ok=True)
ok_all = True


def check(name, cond, info):
    global ok_all
    ok_all &= bool(cond)
    print(f"[{'OK ' if cond else 'FAIL'}] {name}: {info}")


# ---------------------------------------------------------------- Test 1: basin / mass conservation
print("\n=== Test 1: Basin (mass conservation) ===")
z, prof = load_dem(D / "03_basin_mass_test.tif")
src = np.zeros_like(z, bool); src[50, 50] = True
Q, t_fill = 100.0, 1600.0                      # 100 m³/s * 1600 s = 160,000 m³ -> 1.0 m
sim = LocalInertial(z, prof["dx"], n=0.03, boundary=dict(N="closed", S="closed", W="closed", E="closed"),
                    inflows=[Inflow(src, lambda t: Q if t < t_fill else 0.0)])
sim.run(3 * 3600, out_every=1800, verbose=False)
floor = sim.h[10:90, 10:90]
wse = (sim.h + np.nan_to_num(z))[10:90, 10:90]
check("mass error", abs(sim.mass_error()) < 1e-6, f"{sim.mass_error():.1e}")
check("mean depth = 1.000 m", abs(floor.mean() - 1.0) < 1e-3, f"{floor.mean():.4f} m")
check("water surface flat", np.ptp(wse) < 0.02, f"range {np.ptp(wse) * 100:.2f} cm")

# ---------------------------------------------------------------- Test 2: V-shaped valley / normal flow
print("\n=== Test 2: V-shaped valley (steady flow, Manning consistency) ===")
z, prof = load_dem(D / "01_v_valley.tif")
dx, S, n, Q = prof["dx"], 0.002, 0.03, 50.0
river = np.zeros_like(z, bool); river[99:102, :] = True
sim = LocalInertial(z, dx, n=n, outlet_slope=S, inflows=[Inflow(edge_cells(river, "W"), constant(Q))])
t0 = time.time()
sim.run(4 * 3600, out_every=3600)
Q_out = sim.qx[:, -1].sum() * dx
Q_mid = sim.qx[:, 150].sum() * dx
hc = sim.h[:, 150]
Q_manning = ((1 / n) * hc ** (5 / 3) * np.sqrt(S)).sum() * dx
check("discharge at outlet = inflow", abs(Q_out / Q - 1) < 0.02, f"{Q_out:.1f} of {Q:.0f} m³/s")
check("discharge at mid-valley = inflow", abs(Q_mid / Q - 1) < 0.02, f"{Q_mid:.1f} m³/s")
check("Manning consistency at mid-valley", abs(Q_manning / Q - 1) < 0.05, f"Manning gives {Q_manning:.1f} m³/s")
check("mass error", abs(sim.mass_error()) < 1e-6, f"{sim.mass_error():.1e}  (run time {time.time() - t0:.0f} s)")
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].plot(np.arange(z.shape[1]) * dx / 1000, sim.h[100], label="depth at channel centre")
ax[0].set(xlabel="km (east)", ylabel="h [m]", title="V-shaped valley: longitudinal water depth profile (steady)")
rows = slice(85, 116)
ax[1].fill_between(np.arange(85, 116) * dx, z[rows, 150], z[rows, 150].min() - 0.5, color="tan")
ax[1].fill_between(np.arange(85, 116) * dx, z[rows, 150], z[rows, 150] + sim.h[rows, 150], color="tab:blue")
ax[1].set(xlabel="m (north-south)", ylabel="Elevation [m]", title="Cross-section at mid-valley")
plt.tight_layout(); plt.savefig(OUT / "test2_v_valley.png", dpi=110); plt.close()

# ---------------------------------------------------------------- Test 3: floodplain, flood wave
print("\n=== Test 3: Floodplain (flood wave 600 m³/s) ===")
z, prof = load_dem(D / "02_floodplain.tif")
dx = prof["dx"]
river = np.load(D / "02_river_mask.npy")
nmap = np.where(river, 0.03, 0.04)
Qfun = hydrograph(q_base=60, q_peak=600, t_peak_h=2.5, width_h=1.0)
sim = LocalInertial(z, dx, n=nmap, outlet_slope=0.0015, inflows=[Inflow(edge_cells(river, "W"), Qfun)])
# initial state: let the base flow of 60 m³/s settle
t0 = time.time()
snaps = sim.run(7 * 3600, out_every=900, verbose=False)
print(f"  run time {time.time() - t0:.0f} s, max depth {sim.h_max.max():.2f} m, "
      f"max flooded {max(s[1].__gt__(0.1).sum() for s in snaps) * dx * dx / 1e6:.2f} km²")
check("mass error", abs(sim.mass_error()) < 1e-6, f"{sim.mass_error():.1e}")

# test objects
X, Y = np.meshgrid(np.arange(z.shape[1]) * dx, np.arange(z.shape[0]) * dx)
cx = 1450.0
river_y = 2000 + 350 * np.sin(2 * np.pi * X / 2500) * (0.6 + 0.4 * np.cos(2 * np.pi * X / 6000))
cy = river_y[0, int(cx / dx)] + 420
senke = np.hypot(X - cx, Y - cy) < 150
stadt = (X > 2800) & (X < 3600) & (Y < river_y - 120) & (Y > river_y - 500)
check("isolated depression stays dry (2D)", sim.h_max[senke].max() < 0.01, f"max {sim.h_max[senke].max():.3f} m")
print(f"  town: max depth {sim.h_max[stadt].max():.2f} m, flooded town area "
      f"{(sim.h_max[stadt] > 0.1).mean() * 100:.0f} %")
up, down = (X > 4300) & (X < 4580), (X > 4620) & (X < 4900)
fp = ~river & np.isfinite(z) & (np.abs(Y - river_y) < 500)
wse_up = np.nanmean(np.where(fp & up & (sim.h_max > 0.1), sim.h_max, np.nan))
wse_dn = np.nanmean(np.where(fp & down & (sim.h_max > 0.1), sim.h_max, np.nan))
check("backwater at the road embankment", wse_up > wse_dn, f"floodplain depth upstream {wse_up:.2f} m, downstream {wse_dn:.2f} m")

# bathtub model for comparison
d_conn = bathtub(z, river, stage=4.0, connected=True)
d_noconn = bathtub(z, river, stage=4.0, connected=False)
check("bathtub with connectivity: depression dry", d_conn[senke].max() == 0, f"{d_conn[senke].max():.2f} m")
check("bathtub without connectivity: depression (wrongly) wet", d_noconn[senke].max() > 0,
      f"{d_noconn[senke].max():.2f} m  <- exactly the error the 2D model must avoid")

# export for the UI
meta = export_for_ui(OUT / "floodplain_ui", prof, snaps, sim,
                     scenario=dict(name="Test wave", q_peak_m3s=600, t_peak_h=2.5))
print(f"  UI export: {len(meta['steps'])} time steps -> {OUT / 'floodplain_ui'}")

# figure
ext = [0, z.shape[1] * dx / 1000, 0, z.shape[0] * dx / 1000]
fig, axs = plt.subplots(2, 2, figsize=(15, 9.5))
hill = np.nan_to_num(np.clip(z, 104, 135), nan=135)
for ax, (title, d) in zip(axs.flat[:3], [("2D local inertial: maximum depth", sim.h_max),
                                         ("Bathtub + connectivity (stage +4 m)", d_conn),
                                         ("Bathtub WITHOUT connectivity (stage +4 m)", d_noconn)]):
    ax.imshow(hill, cmap="Greys", extent=ext, alpha=0.6)
    im = ax.imshow(np.where(d > 0.05, d, np.nan), cmap="Blues", vmin=0, vmax=4, extent=ext)
    ax.set_title(title); ax.set_xlabel("km"); plt.colorbar(im, ax=ax, label="Depth [m]", shrink=0.8)
ts = np.arange(0, 7 * 3600, 300)
ax = axs[1, 1]
ax.plot(ts / 3600, [Qfun(t) for t in ts], label="inflow Q(t)")
ax.plot([s["t_s"] / 3600 for s in meta["steps"]], [s["wet_area_km2"] * 100 for s in meta["steps"]],
        "o-", label="flooded area [ha]")
ax.set(xlabel="Time [h]", title="Flood wave and inundation"); ax.legend(); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig(OUT / "test3_floodplain.png", dpi=110); plt.close()

# ---------------------------------------------------------------- Test 4: GPU version (Apple Silicon with MLX only)
if HAVE_MLX:
    print("\n=== Test 4: GPU version (MLX, float32) ===")
    # 4a) basin as in Test 1
    zb, profb = load_dem(D / "03_basin_mass_test.tif")
    srcb = np.zeros_like(zb, bool); srcb[50, 50] = True
    Qb, t_fillb = 100.0, 1600.0                                             # as in Test 1 -> 1.0 m
    gpu = LocalInertialGPU(zb, profb["dx"], batch=1, boundary=dict(N="closed", S="closed", W="closed", E="closed"),
                           inflow_masks=[srcb], out_every=t_fillb)
    gpu.set_case(0, n=0.03, inflows=[(Qb, Qb, 0.0, 1.0)], t_end=3 * 3600)  # constant Qb ...
    for s, t, final in gpu.run():
        if abs(t - t_fillb) < 1:
            gpu.hyd[s] = 0.0                                                 # ... until t_fillb
    rb = gpu.case(0)
    floor = rb.h[10:90, 10:90]
    wse = (rb.h + np.nan_to_num(zb))[10:90, 10:90]
    check("GPU mass error basin", abs(rb.mass_error()) < 1e-5, f"{rb.mass_error():.1e}")
    check("GPU mean depth = 1.000 m", abs(floor.mean() - 1.0) < 1e-3, f"{floor.mean():.4f} m")
    check("GPU water surface flat", np.ptp(wse) < 0.02, f"range {np.ptp(wse) * 100:.2f} cm")
    # 4b) Floodplain as in Test 3, comparison with the CPU
    t0 = time.time()
    _, rg = simulate_gpu(z, dx, 7 * 3600, n=nmap, inflows=[(edge_cells(river, "W"), (60, 600, 2.5, 1.0))],
                         outlet_slope=0.0015)
    m = (rg.h_max > 0.1) | (sim.h_max > 0.1)
    rmse = np.sqrt(np.mean((rg.h_max - sim.h_max)[m] ** 2))
    a, b = sim.h_max > 0.1, rg.h_max > 0.1
    csi_gc = (a & b).sum() / max((a | b).sum(), 1)
    print(f"  GPU run time {time.time() - t0:.0f} s (one case)")
    check("GPU = CPU: maximum depth", rmse < 0.02, f"RMSE {rmse * 100:.2f} cm")
    check("GPU = CPU: flood extent", csi_gc > 0.99, f"CSI {csi_gc:.4f}")
    check("GPU mass error floodplain", abs(rg.mass_error()) < 1e-5, f"{rg.mass_error():.1e}")
    check("GPU isolated depression stays dry", rg.h_max[senke].max() < 0.01, f"max {rg.h_max[senke].max():.3f} m")
else:
    print("\n(Test 4 skipped: MLX not installed; Apple Silicon only: pip install mlx)")

# ---------------------------------------------------------------- Test 5: scenario files (input format)
print("\n=== Test 5: scenario files ===")
from flood_modeling import Scenario, simulate  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
base = Scenario.from_json(ROOT / "examples" / "scenarios" / "floodplain_test.json")
blocked = Scenario.from_json(ROOT / "examples" / "scenarios" / "floodplain_blocked_culvert.json")
res_base, res_blocked = simulate([base, blocked])
a, b = res_base.max_depth > 0.1, sim.h_max > 0.1
check("scenario file = direct run (Test 3): flood extent", (a & b).sum() / max((a | b).sum(), 1) > 0.99,
      f"CSI {(a & b).sum() / max((a | b).sum(), 1):.4f} ({res_base.backend})")
up = (X > 4300) & (X < 4580) & (np.abs(Y - river_y) > 50) & (np.abs(Y - river_y) < 400)
check("blocked culvert raises the water upstream", res_blocked.max_depth[up].mean() > res_base.max_depth[up].mean() + 1,
      f"{res_base.max_depth[up].mean():.2f} m -> {res_blocked.max_depth[up].mean():.2f} m")
meta = res_blocked.export(OUT / "scenario_blocked_culvert")
check("scenario export: result.json holds scenario and summary",
      meta["scenario"]["setup"]["modifications"][0]["cells"] > 0 and "flooded_km2" in meta["scenario"]["summary"],
      f"{len(meta['steps'])} time steps")
fc = res_base.flood_extent([0.1, 0.5])
poly_km2 = {t: sum(f["properties"]["area_km2"] for f in fc["features"] if f["properties"]["min_depth_m"] == t)
            for t in (0.1, 0.5)}
check("flood extent polygons match the flooded area", all(abs(poly_km2[t] - fc["properties"][f"area_km2_over_{t:g}m"]) < 0.02
                                                          for t in (0.1, 0.5)),
      f"> 0.1 m: {poly_km2[0.1]:.3f} km², > 0.5 m: {poly_km2[0.5]:.3f} km², {len(fc['features'])} polygons")
lon, lat = fc["features"][0]["geometry"]["coordinates"][0][0]
check("flood extent polygons are in WGS84", 6 < lon < 8 and 50 < lat < 51, f"first point {lon:.4f}, {lat:.4f}")
check("export writes flood_extent.geojson", (OUT / "scenario_blocked_culvert" / "flood_extent.geojson").exists(), "")
try:
    Scenario.from_dict({"terrain": {"dem": "x.tif", "river": "r.geojson"}, "inflow": {}})
    check("invalid scenario is rejected", False, "no error")
except ValueError as e:
    check("invalid scenario is rejected", True, str(e))

# ------------------------------------------------------------------ flooded and cut-off roads
print("\nTest 6: flooded and cut-off roads")
from rasterio.transform import from_origin as _fo
from rasterio.warp import transform as _warp
from flood_modeling.roads import flooded_roads
_T, _crs = _fo(360000, 5600000, 10, 10), "EPSG:25832"
_d = np.zeros((100, 100)); _d[:, 30:36] = 1.0; _d[:, 60:66] = 0.2          # deep band and shallow band


def _ll(pts):
    lo, la = _warp(_crs, "EPSG:4326", [360005 + 10 * c for c, r in pts], [5599995 - 10 * r for c, r in pts])
    return [[a, b] for a, b in zip(lo, la)]


_main = dict(id=1, name="Main", coords=_ll([(-5, 50), (48, 50), (105, 50)]))     # crosses both bands
_spur = dict(id=2, name="Spur", coords=[_main["coords"][1], *_ll([(48, 20)])])  # dead end north of the middle
_rf = flooded_roads([_main, _spur], _d, _T, _crs)
_kinds = sorted({f["properties"]["kind"] for f in _rf["features"]})
check("roads: deep band impassable, shallow band wet", _kinds == ["impassable", "wet"], f"kinds {_kinds}")
check("roads: no road cut off while one end stays passable", _rf["properties"]["cut_off_km"] == 0, "")
_d2 = _d.copy(); _d2[:, 60:66] = 1.0                                         # both bands deep
_rf2 = flooded_roads([_main, _spur], _d2, _T, _crs)
check("roads: street between two impassable sections is cut off", 0.5 < _rf2["properties"]["cut_off_km"] < 0.6,
      f"{_rf2['properties']['cut_off_km']} km, areas {[a['roads'] for a in _rf2['properties']['cut_off_areas']]}")
_esc = dict(id=3, name="Escape", coords=[*_ll([(48, 20)]), *_ll([(48, -5)])])  # dry way out to the north
check("roads: dry way out -> not cut off", flooded_roads([_main, _spur, _esc], _d2, _T, _crs)["properties"]["cut_off_km"] == 0, "")
_lone = dict(id=4, name="Lonely", coords=_ll([(80, 80), (90, 90)]))           # unconnected even without water
check("roads: roads unconnected anyway are not counted",
      flooded_roads([_main, _spur, _lone], _d2, _T, _crs)["properties"]["cut_off_km"] == _rf2["properties"]["cut_off_km"], "")

print("\nALL TESTS PASSED" if ok_all else "\nSOME TESTS FAILED")
