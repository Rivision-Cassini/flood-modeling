"""Training data for the emulator: many simulations with varied parameters.

Each simulation is saved as its own .npz, so an interrupted run can simply be
resumed (cases that already exist are skipped).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from flood_modeling.model import Inflow, LocalInertial, edge_cells, hydrograph

# Default parameter space: name -> (min, max)
DEFAULT_SPACE = {
    "q_peak": (150.0, 1200.0),      # peak discharge [m³/s]
    "width_h": (0.5, 2.5),          # wave width [h] (larger = more volume)
    "n_floodplain": (0.025, 0.08),  # Manning roughness of the floodplain (cropland ... forest/built-up)
}

# Parameter space for real regions with a roughness raster (n.tif from WorldCover): instead of a fixed
# floodplain roughness, a factor applied to the whole raster
REGION_SPACE = {
    "q_peak": (200.0, 1300.0),      # peak discharge at the inflow [m³/s]
    "width_h": (1.0, 4.0),          # wave width [h]
    "n_scale": (0.7, 1.4),          # factor on the roughness from n.tif (uncertainty of the lookup table)
}


def coarsen(z, river, factor):
    """Coarsen the raster by an integer factor. Elevation = mean (NaN-safe),
    river = block contains a river cell, cell invalid only if the whole block is NoData."""
    if factor == 1:
        return z, river
    ny, nx = (z.shape[0] // factor) * factor, (z.shape[1] // factor) * factor
    zb = z[:ny, :nx].reshape(ny // factor, factor, nx // factor, factor)
    import warnings
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        zc = np.nanmean(zb, axis=(1, 3))
        # do not average away the river bed: in river blocks take the lowest elevation
        zmin = np.nanmin(zb, axis=(1, 3))
    rc = river[:ny, :nx].reshape(ny // factor, factor, nx // factor, factor).any(axis=(1, 3))
    zc = np.where(rc, zmin, zc)
    return zc, rc


def latin_hypercube(n, space, seed=0):
    """n parameter combinations spread evenly over the space (Latin hypercube)."""
    rng = np.random.default_rng(seed)
    names = list(space)
    u = np.empty((n, len(names)))
    for j in range(len(names)):
        u[:, j] = (rng.permutation(n) + rng.random(n)) / n
    lo = np.array([space[k][0] for k in names])
    hi = np.array([space[k][1] for k in names])
    return names, lo + u * (hi - lo)


def _wave(params, q_base=None, t_extra_h=1.0):
    """Inflow wave of one case: (q_base [m³/s], t_peak [h], t_end [s]).
    t_extra_h: time after the wave until it has left the domain (long valleys: several hours)."""
    q_peak, width = params["q_peak"], params["width_h"]
    q_base = q_base if q_base is not None else 0.1 * q_peak
    t_peak = 0.5 + 2.0 * width                     # wave starts close to the base flow
    t_end = (t_peak + 2.5 * width + t_extra_h) * 3600
    return q_base, t_peak, t_end


def _roughness(river, params, n_channel, n_map=None):
    """Roughness of one case: river bed n_channel, elsewhere n_floodplain (scalar) or n_map * n_scale."""
    if n_map is not None:
        return np.where(river, n_channel, n_map * params.get("n_scale", 1.0))
    return np.where(river, n_channel, params["n_floodplain"])


def run_case(z, river, dx, params: dict, q_base=None, n_channel=0.03, outlet_slope=0.0015,
             boundary=None, inflow_side="W", n_map=None, t_extra_h=1.0):
    """One simulation; returns (h_max, t_arrival, info)."""
    q_peak, width = params["q_peak"], params["width_h"]
    q_base, t_peak, t_end = _wave(params, q_base, t_extra_h)
    sim = LocalInertial(
        z, dx, n=_roughness(river, params, n_channel, n_map),
        boundary=boundary or dict(N="closed", S="closed", W="closed", E="open"),
        outlet_slope=outlet_slope,
        inflows=[Inflow(edge_cells(river, inflow_side), hydrograph(q_base, q_peak, t_peak, width))],
    )
    t0 = time.time()
    # Early stop: after the peak, as soon as NO cell has raised its max. depth
    # by more than 1 cm within 15 min (h_max can only grow).
    check, prev = 900.0, None
    while sim.t < t_end - 1e-9:
        sim.run(min(sim.t + check, t_end), out_every=check, verbose=False)
        if prev is not None and sim.t > t_peak * 3600 and float((sim.h_max - prev).max()) < 0.01:
            break
        prev = sim.h_max.copy()
    info = dict(runtime_s=round(time.time() - t0, 1), mass_error=sim.mass_error(),
                t_end_h=sim.t / 3600, max_depth=float(sim.h_max.max()))
    return sim.h_max.astype(np.float32), sim.t_arrival.astype(np.float32), info


_W = {}


def _init_worker(z, river, dx, run_kwargs):
    """Each process runs single-threaded; the parallelism comes from the processes."""
    try:
        import numba
        numba.set_num_threads(1)
    except Exception:
        pass
    _W.update(z=z, river=river, dx=dx, kw=run_kwargs)


def _work(job):
    i, names, x, path = job
    p = dict(zip(names, map(float, x)))
    hmax, tarr, info = run_case(_W["z"], _W["river"], _W["dx"], p, **_W["kw"])
    np.savez_compressed(path, h_max=hmax, t_arrival=tarr, x=x, **info)
    return i, p, info


def default_gpu_batch(z):
    """How many cases the GPU runs at once. Measured on an M1 Pro: fastest with 2-4 million
    cells per step in total (e.g. 48 cases of 200 x 300); beyond that it gets slower again."""
    return int(max(1, min(64, 3e6 // np.asarray(z).size)))


def _generate_gpu(z, river, dx, jobs, report, batch=None, q_base=None, n_channel=0.03,
                  outlet_slope=0.0015, boundary=None, inflow_side="W", n_map=None, t_extra_h=1.0):
    """Like run_case for all jobs, but with batch cases at once on the GPU. When a case is finished,
    the next one is loaded into its slot right away. Same output files as the CPU variant."""
    from flood_modeling.model.local_inertial_gpu import LocalInertialGPU

    check = 900.0
    B = min(len(jobs), batch or default_gpu_batch(z))
    sim = LocalInertialGPU(z, dx, batch=B, boundary=boundary or dict(N="closed", S="closed", W="closed", E="open"),
                           outlet_slope=outlet_slope, inflow_masks=[edge_cells(river, inflow_side)], out_every=check)
    # long waves first, so that no single long case is left running alone at the end
    pending = sorted(jobs, key=lambda j: -float(j[2][list(j[1]).index("width_h")]))
    slots = {}

    def load(s):
        i, names, x, path = job = pending.pop(0)
        p = dict(zip(names, map(float, x)))
        qb, t_peak, t_end = _wave(p, q_base, t_extra_h)
        sim.set_case(s, n=_roughness(river, p, n_channel, n_map),
                     inflows=[(qb, p["q_peak"], t_peak, p["width_h"])], t_end=t_end)
        slots[s] = dict(job=job, p=p, t_peak=t_peak, prev=None, t0=time.time())

    for s in range(B):
        load(s)
    for s, t, final in sim.run():
        st = slots[s]
        hm = sim.h_max_of(s)
        # same early stop as in run_case
        if not final and not (st["prev"] is not None and t > st["t_peak"] * 3600
                              and float((hm - st["prev"]).max()) < 0.01):
            st["prev"] = hm
            continue
        i, names, x, path = st["job"]
        res = sim.case(s)
        # runtime_s: time in the slot divided by the number of slots = share of compute time per case
        info = dict(runtime_s=round((time.time() - st["t0"]) / B, 1), mass_error=res.mass_error(),
                    t_end_h=res.t / 3600, max_depth=float(res.h_max.max()))
        np.savez_compressed(path, h_max=res.h_max.astype(np.float32), t_arrival=res.t_arrival.astype(np.float32),
                            x=x, **info)
        report(i, st["p"], info)
        if pending:
            load(s)
        else:
            sim.stop(s)


def generate(z, river, dx, outdir, n=200, space=None, seed=0, workers=None, backend="cpu", batch=None,
             shard=None, **run_kwargs):
    """Generates n cases in outdir/case_XXXX.npz plus design.json. Resumable.
    workers: number of parallel processes (default: all cores).
    backend: "cpu" (Numba, one case per process) or "gpu" (MLX: Apple Silicon, or NVIDIA via mlx[cuda12] on
    Linux; batch cases at once; default: see default_gpu_batch).
    shard: (k, m) = this machine computes only cases i with i % m == k - 1, so m machines can share one design
    (same n and seed everywhere); afterwards copy all case files into one folder."""
    import os
    from concurrent.futures import ProcessPoolExecutor, as_completed

    space = space or DEFAULT_SPACE
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    names, X = latin_hypercube(n, space, seed)
    (out / "design.json").write_text(json.dumps(dict(names=names, space=space, seed=seed, n=n, dx=dx,
                                                     shape=list(z.shape), X=X.tolist()), indent=1))
    np.save(out / "valid.npy", np.isfinite(z))
    np.save(out / "z.npy", z.astype(np.float32))          # terrain (for the water-surface emulator)
    np.save(out / "river.npy", river)
    k, m = shard or (1, 1)
    if not 1 <= k <= m:
        raise ValueError("shard must be k/m with 1 <= k <= m")
    jobs = [(i, names, x, out / f"case_{i:04d}.npz") for i, x in enumerate(X)
            if i % m == k - 1 and not (out / f"case_{i:04d}.npz").exists()]
    if m > 1:
        print(f"shard {k}/{m}: cases {', '.join(str(j[0]) for j in jobs[:6])}{' ...' if len(jobs) > 6 else ''}")
    workers = workers or os.cpu_count() or 1
    if backend == "gpu":
        par = min(len(jobs), batch or default_gpu_batch(z))
        print(f"{len(jobs)} pending cases, GPU (MLX), {par} cases at once",
              flush=True)
    elif backend == "cpu":
        par = workers
        print(f"{len(jobs)} pending cases, {workers} parallel processes", flush=True)
    else:
        raise ValueError("backend must be 'cpu' or 'gpu'")
    if not jobs:
        return
    t0, done = time.time(), 0

    def report(i, p, info):
        nonlocal done
        done += 1
        el = time.time() - t0
        # estimate only once every parallel slot has finished once (before that the rate is too low)
        rest = f"approx. {el / done * (len(jobs) - done) / 60:.0f} min left" if done >= par else "estimating time left"
        print(f"[{done:4d}/{len(jobs)}] case {i:4d}: " + ", ".join(f"{k}={v:.3g}" for k, v in p.items())
              + f" | max {info['max_depth']:.2f} m | {info['runtime_s']:.0f} s | {rest}", flush=True)

    if backend == "gpu":
        _generate_gpu(z, river, dx, jobs, report, batch=batch, **run_kwargs)
        return
    if workers == 1:
        _init_worker(z, river, dx, run_kwargs)
        for job in jobs:
            report(*_work(job))
        return
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(z, river, dx, run_kwargs)) as ex:
        futs = [ex.submit(_work, j) for j in jobs]
        for f in as_completed(futs):
            report(*f.result())


def load_dataset(outdir):
    """Loads all finished cases: X (n, p), H (n, ny, nx), names, valid mask.
    outdir: one folder or a list of folders (e.g. designs with different seeds on the same terrain)."""
    dirs = [Path(outdir)] if isinstance(outdir, (str, Path)) else [Path(d) for d in outdir]
    names = None
    X, H = [], []
    for out in dirs:
        design = json.loads((out / "design.json").read_text())
        if names is not None and design["names"] != names:
            raise ValueError(f"{out}: parameters {design['names']} differ from {names}")
        names = design["names"]
        for f in sorted(out.glob("case_*.npz")):
            d = np.load(f)
            X.append(d["x"])
            H.append(d["h_max"])
    return np.array(X), np.array(H), names, np.load(dirs[0] / "valid.npy")


def load_terrain(outdir):
    """Terrain z of the dataset (coarsened, as in the simulation), if saved. outdir: folder or list of folders."""
    f = Path(outdir if isinstance(outdir, (str, Path)) else outdir[0]) / "z.npy"
    return np.load(f).astype(np.float64) if f.exists() else None
