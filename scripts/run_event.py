#!/usr/bin/env python3
"""Run a flood event for a prepared region (see prepare_region.py) and export it for the UI.
Several peak discharges run simultaneously on the Mac GPU.

Example (Ahr, July 2021; reconstructions of the peak at Altenahr: approx. 750 to 1150 m³/s):
    python scripts/run_event.py data/ahr/dgm1_20m --q-peak 750 950 1150 -o results/ahr_dgm1_20m_2021

For each peak discharge, a folder q0750/, q0950/ ... is created in the export_for_ui format
(depth GeoTIFF per time step, max_depth.tif, arrival_time_min.tif, result.json) and the flood extent
polygons (flood_extent.geojson); overview.png shows all scenarios.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from flood_modeling import (HAVE_MLX, Inflow, LocalInertial, LocalInertialGPU, edge_cells, export_for_ui,
                            hydrograph, load_dem)
from flood_modeling.extent import extent_geojson, write_geojson


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("region", help="folder from prepare_region.py (dem.tif, river.npy, region.json)")
    p.add_argument("--q-peak", type=float, nargs="+", default=[950.0], help="peak discharge [m³/s]")
    p.add_argument("--inflow-csv", help="inflow as a time series instead of a bell curve: CSV with columns "
                                        "time_h,q_m3s (e.g. from the data package: python -m flood_data efas); replaces --q-peak")
    p.add_argument("--scale", type=float, nargs="+", default=[1.0],
                   help="with --inflow-csv: scenarios as multiples of the time series, e.g. 1 1.5 2")
    p.add_argument("--q-base", type=float, default=20.0, help="base discharge before the flood wave [m³/s]")
    p.add_argument("--t-peak-h", type=float, default=8.0, help="time of the peak [h]")
    p.add_argument("--width-h", type=float, default=3.0, help="width of the flood wave [h]")
    p.add_argument("--t-end-h", type=float, default=20.0, help="simulation duration [h]")
    p.add_argument("--n-channel", type=float, default=0.035, help="Manning roughness of the river channel")
    p.add_argument("--n-floodplain", type=float, default=0.06,
                   help="Manning roughness of the floodplain (only without n.tif in the region folder or with --uniform-n)")
    p.add_argument("--uniform-n", action="store_true", help="ignore n.tif, use uniform roughness")
    p.add_argument("--out-every-min", type=float, default=15.0, help="interval between time steps for the UI [min]")
    p.add_argument("--cpu", action="store_true", help="CPU instead of GPU")
    p.add_argument("--name", default="Flood", help="scenario name in result.json")
    p.add_argument("--polygon-thresholds", type=float, nargs="+", default=[0.1],
                   help="depths [m] for the flood extent polygons (flood_extent.geojson), e.g. 0.1 0.5")
    p.add_argument("-o", "--out", required=True)
    a = p.parse_args()

    reg = Path(a.region)
    meta = json.loads((reg / "region.json").read_text())
    z, prof = load_dem(reg / "dem.tif")
    river = np.load(reg / "river.npy")
    dx = prof["dx"]
    if (reg / "n.tif").exists() and not a.uniform_n:                 # from prepare_region.py --landcover
        n_map, _ = load_dem(reg / "n.tif")
        n = np.where(river, a.n_channel, np.nan_to_num(n_map, nan=a.n_floodplain))
        n_source = "n.tif (" + meta.get("roughness", {}).get("source", "roughness raster") + ")"
    else:
        n = np.where(river, a.n_channel, a.n_floodplain)
        n_source = f"uniform {a.n_floodplain}"
    src = edge_cells(river, meta["inflow_side"])
    boundary = {s: "closed" for s in "NSWE"}
    boundary[meta["outlet_side"]] = "open"
    slope = max(meta.get("bed_slope", 0.001), 1e-4)
    t_end, every = a.t_end_h * 3600, a.out_every_min * 60
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # Scenarios: (folder name, label, inflow for the GPU, Q(t) for the CPU, scenario info)
    scenarios = []
    if a.inflow_csv:
        tab = np.genfromtxt(a.inflow_csv, delimiter=",", names=True)
        th, qq = np.asarray(tab["time_h"], float), np.asarray(tab["q_m3s"], float)
        for f in a.scale:
            ts, qs = th * 3600, qq * f
            scenarios.append((f"series_x{f:.2f}", f"time series x{f:g} (peak {qs.max():.0f} m³/s)", (ts, qs),
                              (lambda ts=ts, qs=qs: (lambda t: float(np.interp(t, ts, qs))))(),
                              dict(inflow_csv=str(a.inflow_csv), scale=f, q_peak_m3s=float(qs.max()))))
    else:
        for q in a.q_peak:
            scenarios.append((f"q{int(round(q)):04d}", f"peak discharge {q:.0f} m³/s",
                              (a.q_base, q, a.t_peak_h, a.width_h), hydrograph(a.q_base, q, a.t_peak_h, a.width_h),
                              dict(q_peak_m3s=q, q_base_m3s=a.q_base, t_peak_h=a.t_peak_h, width_h=a.width_h)))
    print(f"Grid {z.shape}, dx {dx} m, inflow {meta['inflow_side']} ({src.sum()} cells), "
          f"outlet {meta['outlet_side']}, roughness {n_source}, {len(scenarios)} scenarios, "
          f"{'CPU' if a.cpu or not HAVE_MLX else 'GPU'}")

    t0 = time.time()
    results = {}
    if a.cpu or not HAVE_MLX:
        for key, label, _, qfun, info in scenarios:
            sim = LocalInertial(z, dx, n=n, boundary=boundary, outlet_slope=slope, inflows=[Inflow(src, qfun)])
            snaps = sim.run(t_end, out_every=every, verbose=True)
            results[key] = (label, info, snaps, sim)
    else:
        sim = LocalInertialGPU(z, dx, batch=len(scenarios), boundary=boundary, outlet_slope=slope,
                               inflow_masks=[src], out_every=every, table_hours=a.t_end_h if a.inflow_csv else 0.0)
        snaps = {}
        for s, (key, label, inflow, _, info) in enumerate(scenarios):
            sim.set_case(s, n=n, inflows=[inflow], t_end=t_end)
            snaps[s] = [(0.0, np.zeros(z.shape))]
        for s, t, final in sim.run():
            snaps[s].append((t, np.array(sim.h[s])))
            if s == 0 and (len(snaps[0]) % 4 == 1 or final):          # progress about every hour
                print(f"  {t / 3600:5.1f} of {a.t_end_h:g} h simulated, {time.time() - t0:5.0f} s", flush=True)
        for s, (key, label, _, _, info) in enumerate(scenarios):
            results[key] = (label, info, snaps[s], sim.case(s))
    print(f"Run time {time.time() - t0:.0f} s")

    summary = []
    for key, (label, info, snaps, res) in results.items():
        q = info["q_peak_m3s"]
        scen = dict(name=a.name, **info, n_channel=a.n_channel, roughness=n_source, region=meta.get("river"),
                    dem_source=meta.get("dem_source"), attribution=meta.get("attribution"))
        m = export_for_ui(out / key, prof, snaps, res, scenario=scen)
        write_geojson(extent_geojson(res.h_max, prof["transform"], prof["crs"], thresholds=a.polygon_thresholds,
                                     properties=dict(scenario=label)), out / key / "flood_extent.geojson")
        wet = res.h_max > res.wet_threshold
        summary.append(dict(scenario=key, q_peak=q, max_depth_m=round(float(res.h_max.max()), 2),
                            flooded_km2=round(float(wet.sum() * dx * dx / 1e6), 2),
                            mass_error=float(f"{res.mass_error():.1e}"), steps=len(m["steps"])))
        print(f"  {label}: max depth {summary[-1]['max_depth_m']:.2f} m, "
              f"flooded (> {res.wet_threshold} m) {summary[-1]['flooded_km2']:.2f} km², "
              f"mass error {res.mass_error():.1e}")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ny, nx = z.shape
    ext = [0, nx * dx / 1000, 0, ny * dx / 1000]
    k = len(results)
    fig, axs = plt.subplots(k + 1, 1, figsize=(13, 3.6 * k + 3.2))
    axs = np.atleast_1d(axs)
    shade = np.nan_to_num(z, nan=np.nanmax(z))
    for ax, (key, (label, info, snaps, res)) in zip(axs, results.items()):
        ax.imshow(shade, cmap="Greys_r", extent=ext, alpha=0.55)
        im = ax.imshow(np.where(res.h_max > 0.1, res.h_max, np.nan), cmap="Blues", vmin=0, vmax=6, extent=ext)
        ax.set_title(f"Maximum water depth, {label}", fontsize=10)
        plt.colorbar(im, ax=ax, label="m", shrink=0.8)
    ax = axs[-1]
    for key, (label, info, snaps, res) in results.items():
        ts = np.array([t for t, _ in snaps]) / 3600
        ax.plot(ts, [(h > 0.1).sum() * dx * dx / 1e6 for _, h in snaps], label=label)
    ax.set(xlabel="Time [h]", ylabel="Flooded [km²]", title="Flooded area over time")
    ax.legend(); ax.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(out / "overview.png", dpi=95); plt.close()
    print(f"Written: {out}/ (one folder per scenario, summary.json, overview.png)")


if __name__ == "__main__":
    main()
