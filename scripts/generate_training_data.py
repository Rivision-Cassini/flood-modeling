#!/usr/bin/env python3
"""Generate training data for the emulator. Uses all CPU cores (one simulation per core).
Resumable: if interrupted, just start it again; finished cases are skipped.

Example (floodplain test raster, 20 m grid, 200 cases, all cores):
    python scripts/generate_training_data.py data/test_rasters/02_floodplain.tif \
        --river data/test_rasters/02_river_mask.npy --coarsen 2 -n 200 -o training/floodplain_20m

Real region (folder from prepare_region.py with --landcover, so it contains n.tif):
    python scripts/generate_training_data.py --region data/ahr/dgm1_20m -n 80 --gpu -o training/ahr_dgm1_20m
    Inflow/outlet boundaries and slope come from region.json. Parameters: q_peak, width_h and n_scale
    (factor applied to the roughness from n.tif); default ranges: see REGION_SPACE in dataset.py.

River mask: .npy (bool, same shape as the DEM) or GeoTIFF (river = value > 0).
The inflow enters where the river crosses the --inflow-side boundary.

--gpu runs on the GPU with MLX: Apple Silicon (pip install mlx) or an NVIDIA GPU on Linux
(pip install "mlx[cuda12]"). Same output files; an interrupted run can be resumed with or without --gpu.

Several machines, one design: give every machine the same -n and --seed and its own --shard k/m, e.g.
    Mac:      ... -n 150 --seed 1 --gpu --shard 1/3 -o training/ahr_s1
    laptop 2: ... -n 150 --seed 1 --shard 2/3 -o training/ahr_s1
then copy all case_*.npz into one folder. Train on several folders at once:
    python scripts/train_emulator.py training/ahr_dgm1_20m training/ahr_s1 -o models/emulator_ahr_20m.joblib
"""
import argparse
import json
from pathlib import Path

import numpy as np

from flood_modeling import load_dem
from flood_emulator.dataset import DEFAULT_SPACE, REGION_SPACE, coarsen, generate


def load_mask(path):
    if path.endswith(".npy"):
        return np.load(path).astype(bool)
    import rasterio
    with rasterio.open(path) as s:
        return s.read(1) > 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dem", nargs="?", help="elevation raster (not needed with --region)")
    p.add_argument("--river", help="river mask (not needed with --region)")
    p.add_argument("--region", help="folder from prepare_region.py (dem.tif, river.npy, n.tif, region.json)")
    p.add_argument("--coarsen", type=int, default=None, help="coarsening factor (default 2, with --region 1)")
    p.add_argument("-n", type=int, default=200)
    p.add_argument("-o", "--out", default="training/run")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("-j", "--workers", type=int, default=None, help="parallel processes (default: all cores)")
    p.add_argument("--gpu", action="store_true", help="compute on the GPU (MLX: Apple Silicon or NVIDIA/CUDA on Linux)")
    p.add_argument("--shard", default=None, metavar="K/M", help="compute only part K of M of the design (several machines)")
    p.add_argument("--batch", type=int, default=None, help="with --gpu: cases run simultaneously (default: automatic)")
    p.add_argument("--inflow-side", default=None, choices=list("NSWE"), help="default W, with --region from region.json")
    p.add_argument("--outlet-side", default=None, choices=list("NSWE"), help="default E, with --region from region.json")
    p.add_argument("--outlet-slope", type=float, default=None)
    p.add_argument("--t-extra-h", type=float, default=None,
                   help="simulated time after the flood wave [h] (default 1, with --region 6: long valleys)")
    for k in dict.fromkeys([*DEFAULT_SPACE, *REGION_SPACE]):
        p.add_argument(f"--{k.replace('_', '-')}", type=float, nargs=2, default=None, metavar=("MIN", "MAX"))
    a = p.parse_args()

    n_map = None
    if a.region:
        reg = Path(a.region)
        meta = json.loads((reg / "region.json").read_text())
        z, prof = load_dem(reg / "dem.tif")
        river = np.load(reg / "river.npy")
        if (reg / "n.tif").exists():
            n_map, _ = load_dem(reg / "n.tif")
            n_map = np.nan_to_num(n_map, nan=0.035)
            base_space = REGION_SPACE
        else:
            base_space = DEFAULT_SPACE
        coarsen_f = a.coarsen or 1
        inflow, outlet = a.inflow_side or meta["inflow_side"], a.outlet_side or meta["outlet_side"]
        slope = a.outlet_slope or max(meta.get("bed_slope", 0.0015), 1e-4)
        t_extra = a.t_extra_h if a.t_extra_h is not None else 6.0
    else:
        if not (a.dem and a.river):
            raise SystemExit("specify dem and --river, or --region")
        z, prof = load_dem(a.dem)
        river = load_mask(a.river)
        base_space = DEFAULT_SPACE
        coarsen_f = a.coarsen or 2
        inflow, outlet = a.inflow_side or "W", a.outlet_side or "E"
        slope = a.outlet_slope or 0.0015
        t_extra = a.t_extra_h if a.t_extra_h is not None else 1.0
    z, river = coarsen(z, river, coarsen_f)
    if n_map is not None and coarsen_f > 1:
        ny, nx = river.shape
        n_map = n_map[:ny * coarsen_f, :nx * coarsen_f].reshape(ny, coarsen_f, nx, coarsen_f).mean(axis=(1, 3))
    dx = prof["dx"] * coarsen_f
    space = {k: tuple(getattr(a, k) or v) for k, v in base_space.items()}
    boundary = {s: "closed" for s in "NSWE"}
    boundary[outlet] = "open"
    print(f"Grid {z.shape}, dx = {dx} m, inflow {inflow}, outlet {outlet}, "
          f"roughness {'n.tif x n_scale' if n_map is not None else 'n_floodplain'}, {a.n} cases -> {a.out}")
    print("Parameter space:", {k: tuple(round(x, 4) for x in v) for k, v in space.items()})
    generate(z, river, dx, a.out, n=a.n, space=space, seed=a.seed, workers=a.workers,
             backend="gpu" if a.gpu else "cpu", batch=a.batch,
             shard=tuple(int(v) for v in a.shard.split("/")) if a.shard else None,
             outlet_slope=slope, boundary=boundary, inflow_side=inflow, n_map=n_map, t_extra_h=t_extra)


if __name__ == "__main__":  # required for multiprocessing on Windows/macOS
    main()
