"""LocalInertial on the GPU (Apple Silicon, Metal via MLX): many cases at once.

Same scheme as local_inertial.py (Bates et al. 2010, smoothing after de Almeida et al. 2012),
same order of operations as the Numba kernel. Differences:

  - B "slots" on the same terrain are computed together in one step; each slot has its own
    roughness, inflow, time step and clock. When a case is finished, the next one can be
    loaded into its slot right away (see dataset.generate, backend="gpu").
  - Computation in float32 (the Mac GPU has no float64). The volume balance is summed in
    float64 on the CPU; the mass error is typically around 1e-6 instead of 1e-15.
  - Inflows: bell curve as in common.hydrograph (constant: q_peak = q_base) or a time series
    (e.g. discharge from EFAS), linearly interpolated on a grid of table_dt seconds.

Each slot pauses at every output time (every out_every seconds) and at its end time.
run() reports these slots; the caller reads results, ends the slot (stop) or loads a
new case (set_case). Example for a single run: see simulate_gpu().
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .common import G

try:
    import mlx.core as mx
    HAVE_MLX = True
except ImportError:  # only available on Apple Silicon: pip install mlx
    HAVE_MLX = False

_EPS_T = 1e-3          # tolerance [s] when comparing times in float32


def _require_mlx():
    if not HAVE_MLX:
        raise ImportError("The GPU variant requires MLX (Apple Silicon only): pip install mlx")


@dataclass
class CaseResult:
    """Result of one slot, usable with export_for_ui (like a LocalInertial object)."""
    dx: float
    wet_threshold: float
    h: np.ndarray
    h_max: np.ndarray
    t_arrival: np.ndarray
    t: float
    V_in: float
    V_out: float

    @property
    def volume(self):
        return float(self.h.sum(dtype=np.float64) * self.dx ** 2)

    def mass_error(self):
        if self.V_in <= 0:
            return 0.0
        return (self.V_in - self.V_out - self.volume) / self.V_in


class LocalInertialGPU:
    """B simulations at once on the same terrain z.

    z, dx, boundary, outlet_slope, h_min, alpha, theta, dt_max, wet_threshold: as in LocalInertial.
    inflow_masks: list of boolean masks (ny, nx) marking the inflow cells, the same for all slots.
    batch: number of slots B.
    out_every: interval [s] between the output times at which run() reports the slots.
    table_hours, table_dt: length [h] and spacing [s] of the grid for time-series inflows (only if needed).
    """

    def __init__(self, z, dx, batch=1, boundary=None, outlet_slope=0.001, inflow_masks=(),
                 h_min=1e-3, alpha=0.5, theta=0.8, dt_max=10.0, wet_threshold=0.1, out_every=900.0,
                 table_hours=0.0, table_dt=600.0):
        _require_mlx()
        z = np.asarray(z, float)
        self.ny, self.nx = ny, nx = z.shape
        self.dx, self.B = float(dx), int(batch)
        self.h_min, self.alpha, self.theta, self.dt_max = h_min, alpha, theta, dt_max
        self.wet_threshold, self.out_every = wet_threshold, float(out_every)
        boundary = boundary or dict(N="closed", S="closed", W="closed", E="open")

        # terrain with ghost cells, as in LocalInertial.__post_init__
        wall = ~np.isfinite(z)
        self.valid = ~wall
        zp = np.pad(np.where(wall, 0.0, z), 1, mode="edge")
        wallp = np.pad(wall, 1, constant_values=False)
        drop = outlet_slope * self.dx
        sides = {"N": (0, slice(1, -1)), "S": (-1, slice(1, -1)),
                 "W": (slice(1, -1), 0), "E": (slice(1, -1), -1)}
        for s, sl in sides.items():
            if boundary.get(s, "closed") == "open":
                zp[sl] -= drop
            else:
                wallp[sl] = True
        for c in [(0, 0), (0, -1), (-1, 0), (-1, -1)]:
            wallp[c] = True

        f32 = mx.float32
        self._zp = mx.array(zp, f32)
        self._blockx = mx.array(wallp[1:-1, :-1] | wallp[1:-1, 1:])
        self._blocky = mx.array(wallp[:-1, 1:-1] | wallp[1:, 1:-1])
        self._valid = mx.array(self.valid.astype(np.float32))
        self._n_valid = float(self.valid.sum())
        masks = [np.asarray(m, bool) for m in inflow_masks]
        self.n_inflows = len(masks)
        if masks:
            self._masks = mx.array(np.stack(masks).astype(np.float32))                  # (I, ny, nx)
            self._kcells = mx.array(np.array([max(m.sum(), 1) for m in masks], np.float32))
        else:
            self._masks = mx.zeros((1, ny, nx), f32)
            self._kcells = mx.ones((1,), f32)

        B = self.B
        # per-slot parameters
        self.n2x = mx.zeros((B, ny, nx + 1), f32)
        self.n2y = mx.zeros((B, ny + 1, nx), f32)
        self.hyd = mx.zeros((B, max(self.n_inflows, 1), 4), f32)   # q_base, q_peak, t_peak_h, width_h
        self.table_dt = float(table_dt)
        self.table_len = max(2, int(np.ceil(table_hours * 3600 / table_dt)) + 2)
        self.tab = mx.zeros((B, max(self.n_inflows, 1), self.table_len), f32)  # time-series inflows
        self.rain = mx.zeros((B,), f32)                              # rain [m/s]
        self.t_end = mx.zeros((B,), f32)
        # per-slot state
        self.h = mx.zeros((B, ny, nx), f32)
        self.qx = mx.zeros((B, ny, nx + 1), f32)
        self.qy = mx.zeros((B, ny + 1, nx), f32)
        self.h_max = mx.zeros((B, ny, nx), f32)
        self.t_arrival = mx.full((B, ny, nx), np.nan, f32)
        self.t = mx.zeros((B,), f32)
        self.t_next = mx.zeros((B,), f32)
        self.c = mx.zeros((B,), f32)                  # wave + flow speed for the time step
        self.active = mx.zeros((B,), mx.bool_)
        self._vin = mx.zeros((B,), f32)               # volume since the last sync
        self._vout = mx.zeros((B,), f32)
        self.V_in = np.zeros(B)                       # accumulated in float64
        self.V_out = np.zeros(B)
        self.steps = 0
        self._step = mx.compile(self._make_step())

    # ------------------------------------------------------------------ loading cases
    def set_case(self, slot, n=0.035, inflows=(), rain_mm_h=0.0, t_end=3600.0):
        """Reset a slot and load a new case into it.
        n: Manning roughness (scalar or raster); inflows: per inflow mask either
        (q_base, q_peak, t_peak_h, width_h) as in common.hydrograph or (t_s, q) as a time series
        (arrays, time in s, discharge in m³/s); t_end: end time [s]."""
        ny, nx = self.ny, self.nx
        n = np.broadcast_to(np.asarray(n, float), (ny, nx))
        n = np.where(np.isfinite(n), n, 0.035)
        np_ = np.pad(n, 1, mode="edge")
        self.n2x[slot] = mx.array((0.5 * (np_[1:-1, :-1] + np_[1:-1, 1:])) ** 2, mx.float32)
        self.n2y[slot] = mx.array((0.5 * (np_[:-1, 1:-1] + np_[1:, 1:-1])) ** 2, mx.float32)
        if len(inflows) != self.n_inflows:
            raise ValueError(f"{self.n_inflows} inflow masks, but {len(inflows)} inflows given")
        hyd = np.zeros((max(self.n_inflows, 1), 4), np.float32)
        hyd[:, 3] = 1.0
        tab = np.zeros((max(self.n_inflows, 1), self.table_len), np.float32)
        grid = np.arange(self.table_len) * self.table_dt
        for i, inf in enumerate(inflows):
            if len(inf) == 2:                                     # time series (t_s, q)
                ts, qs = np.asarray(inf[0], float), np.asarray(inf[1], float)
                if t_end > grid[-1]:
                    raise ValueError(f"Time series only covers {grid[-1] / 3600:.1f} h: set table_hours >= t_end")
                tab[i] = np.interp(grid, ts, qs)
            else:
                hyd[i] = inf
        self.hyd[slot] = mx.array(hyd)
        self.tab[slot] = mx.array(tab)
        self.rain[slot] = rain_mm_h / 1000.0 / 3600.0
        self.t_end[slot] = t_end
        self.h[slot] = 0.0
        self.qx[slot] = 0.0
        self.qy[slot] = 0.0
        self.h_max[slot] = 0.0
        self.t_arrival[slot] = np.nan
        self.t[slot] = 0.0
        self.t_next[slot] = min(self.out_every, t_end)
        self.c[slot] = 0.0
        self.active[slot] = True
        self._vin[slot] = 0.0
        self._vout[slot] = 0.0
        self.V_in[slot] = 0.0
        self.V_out[slot] = 0.0

    def stop(self, slot):
        self.active[slot] = False

    # ------------------------------------------------------------------ one time step (compiled)
    def _make_step(self):
        dx, h_min, alpha, theta, dt_max = self.dx, self.h_min, self.alpha, self.theta, self.dt_max
        wet_thr = self.wet_threshold
        w = 0.5 * (1.0 - theta)

        def smooth(q, axis):
            if theta >= 1.0:
                return q
            if axis == 2:
                mid = theta * q[:, :, 1:-1] + w * (q[:, :, :-2] + q[:, :, 2:])
                return mx.concatenate([q[:, :, :1], mid, q[:, :, -1:]], axis=2)
            mid = theta * q[:, 1:-1, :] + w * (q[:, :-2, :] + q[:, 2:, :])
            return mx.concatenate([q[:, :1, :], mid, q[:, -1:, :]], axis=1)

        def face(q, ea, eb, za, zb, n2, block, dt, axis):
            hf = mx.maximum(ea, eb) - mx.maximum(za, zb)
            slope = (eb - ea) / dx
            hfc = mx.maximum(hf, h_min)
            qt = smooth(q, axis)
            qn = (qt - G * hfc * dt * slope) / (1.0 + G * dt * n2 * mx.abs(q) / hfc ** (7.0 / 3.0))
            return mx.where((hf <= h_min) | block, 0.0, qn)

        tdt, tlen = self.table_dt, self.table_len

        def step(h, qx, qy, h_max, t_arr, t, t_next, c, active, vin, vout,
                 n2x, n2y, hyd, tab, rain, zp, blockx, blocky, valid, masks, kcells):
            # time step per slot; pause at output times / end time (dt = 0)
            dts = mx.minimum(dt_max, alpha * dx / mx.maximum(c, 1e-6))
            dts = mx.minimum(dts, t_next - t)
            dts = mx.where(active, mx.maximum(dts, 0.0), 0.0)
            dt = dts[:, None, None]
            moving = dts > 0                      # paused slots stay exactly unchanged
            mv = moving[:, None, None]
            qx_old, qy_old = qx, qy

            # ghost cells = neighbour cell (open boundaries); closed boundaries are blocked
            hp = mx.pad(h, [(0, 0), (1, 1), (1, 1)], mode="edge")
            eta = hp + zp
            qx = face(qx, eta[:, 1:-1, :-1], eta[:, 1:-1, 1:], zp[1:-1, :-1], zp[1:-1, 1:],
                      n2x, blockx, dt, axis=2)
            qy = face(qy, eta[:, :-1, 1:-1], eta[:, 1:, 1:-1], zp[:-1, 1:-1], zp[1:, 1:-1],
                      n2y, blocky, dt, axis=1)

            # limiter: a cell releases at most what it holds
            out = (mx.maximum(qx[:, :, 1:], 0.0) + mx.maximum(-qx[:, :, :-1], 0.0)
                   + mx.maximum(qy[:, 1:, :], 0.0) + mx.maximum(-qy[:, :-1, :], 0.0)) * dt / dx
            f = mx.where(out > h, h / mx.maximum(out, 1e-30), 1.0)
            fp = mx.pad(f, [(0, 0), (1, 1), (1, 1)])                     # ghost cells release nothing
            qx = mx.where(qx > 0, qx * fp[:, 1:-1, :-1], qx * fp[:, 1:-1, 1:])
            qy = mx.where(qy > 0, qy * fp[:, :-1, 1:-1], qy * fp[:, 1:, 1:-1])

            # mass balance
            h_new = h + (qx[:, :, :-1] - qx[:, :, 1:] + qy[:, :-1, :] - qy[:, 1:, :]) * dt / dx
            h_new = mx.maximum(h_new, 0.0)
            vout = vout + (qx[:, :, -1].sum(axis=1) - qx[:, :, 0].sum(axis=1)
                           + qy[:, -1, :].sum(axis=1) - qy[:, 0, :].sum(axis=1)) * dts * dx
            t_new = t + dts
            h_max = mx.where(mv, mx.maximum(h_max, h_new), h_max)    # paused: h already includes the sources
            t_arr = mx.where(mx.isnan(t_arr) & (h_new > wet_thr) & mv, t_new[:, None, None], t_arr)

            # values for the next time step (as in the Numba kernel: before the sources)
            hm = h_new.max(axis=(1, 2))
            qm = mx.maximum(mx.maximum(mx.abs(qx[:, :, :-1]), mx.abs(qx[:, :, 1:])),
                            mx.maximum(mx.abs(qy[:, :-1, :]), mx.abs(qy[:, 1:, :])))
            um = mx.where(h_new > 0.05, qm / mx.maximum(h_new, 0.05), 0.0).max(axis=(1, 2))
            c_new = mx.sqrt(G * mx.maximum(hm, 0.01)) + um
            c = mx.where(moving, c_new, c)
            qx = mx.where(mv, qx, qx_old)
            qy = mx.where(mv, qy, qy_old)

            # sources at time t (before the time step), as in LocalInertial._sources
            th = t[:, None] / 3600.0
            Q = hyd[:, :, 0] + (hyd[:, :, 1] - hyd[:, :, 0]) * mx.exp(-((th - hyd[:, :, 2]) / hyd[:, :, 3]) ** 2)
            ti = t / tdt                                                 # time series: linear interpolation
            i0 = mx.clip(mx.floor(ti), 0, tlen - 2).astype(mx.int32)
            fr = mx.clip(ti - i0.astype(mx.float32), 0.0, 1.0)[:, None]
            idx = mx.broadcast_to(i0[:, None, None], (tab.shape[0], tab.shape[1], 1))
            qa = mx.take_along_axis(tab, idx, axis=2)[..., 0]
            qb = mx.take_along_axis(tab, idx + 1, axis=2)[..., 0]
            Q = mx.maximum(Q + qa * (1.0 - fr) + qb * fr, 0.0)           # (B, I)
            depth = Q * dts[:, None] / (kcells * dx * dx)               # depth per inflow cell
            h_new = h_new + (depth[:, :, None, None] * masks[None]).sum(axis=1)
            r = rain * dts
            h_new = h_new + r[:, None, None] * valid
            vin = vin + (Q * dts[:, None]).sum(axis=1) + r * self._n_valid * dx * dx
            return h_new, qx, qy, h_max, t_arr, t_new, c, vin, vout

        return step

    def _advance(self):
        (self.h, self.qx, self.qy, self.h_max, self.t_arrival, self.t, self.c,
         self._vin, self._vout) = self._step(
            self.h, self.qx, self.qy, self.h_max, self.t_arrival, self.t, self.t_next, self.c,
            self.active, self._vin, self._vout, self.n2x, self.n2y, self.hyd, self.tab, self.rain,
            self._zp, self._blockx, self._blocky, self._valid, self._masks, self._kcells)
        self.steps += 1

    def _sync(self):
        """Wait for the GPU and accumulate the volumes in float64."""
        mx.eval(self.h, self.qx, self.qy, self.h_max, self.t_arrival, self.t, self.c, self._vin, self._vout)
        self.V_in += np.array(self._vin, np.float64)
        self.V_out += np.array(self._vout, np.float64)
        self._vin = mx.zeros_like(self._vin)
        self._vout = mx.zeros_like(self._vout)

    # ------------------------------------------------------------------ run
    def run(self, sync_every=10):
        """Generator: advances all active slots. Yields (slot, t, final) for every slot that has
        reached an output time (final=False) or its end time (final=True).
        After that the slot continues to the next output time, unless the caller calls
        stop(slot) or loads a new case with set_case(slot, ...). A slot at its end time is
        stopped automatically if no new case is loaded."""
        while True:
            for _ in range(sync_every):
                self._advance()
            self._sync()
            active = np.array(self.active)
            if not active.any():
                return
            t = np.array(self.t)
            t_next = np.array(self.t_next)
            t_end = np.array(self.t_end)
            bad = active & ~np.isfinite(t)
            if bad.any():                                          # NaN state: stop instead of looping forever
                raise RuntimeError(f"simulation became invalid (NaN) in slot(s) {np.flatnonzero(bad).tolist()}; "
                                   "check the DEM for NoData on the river and the inflow cells")
            for s in np.flatnonzero(active & (t >= t_next - _EPS_T)):
                final = bool(t[s] >= t_end[s] - _EPS_T)
                ts = float(t[s])
                yield int(s), ts, final
                if float(np.array(self.t[s])) != ts or not bool(np.array(self.active[s])):
                    continue                                       # new case loaded or stopped
                if final:
                    self.stop(s)
                else:
                    self.t_next[s] = min(ts + self.out_every, float(t_end[s]))

    # ------------------------------------------------------------------ results
    def case(self, slot):
        """Copy of one slot's state as a CaseResult (numpy, float64 balance)."""
        mx.eval(self.h, self.h_max, self.t_arrival)
        return CaseResult(dx=self.dx, wet_threshold=self.wet_threshold,
                          h=np.array(self.h[slot]), h_max=np.array(self.h_max[slot]),
                          t_arrival=np.array(self.t_arrival[slot]), t=float(np.array(self.t[slot])),
                          V_in=float(self.V_in[slot]), V_out=float(self.V_out[slot]))

    def h_max_of(self, slot):
        return np.array(self.h_max[slot])


def simulate_gpu(z, dx, t_end, n=0.035, inflows=(), rain_mm_h=0.0, out_every=900.0, **kwargs):
    """A single run on the GPU with snapshots, counterpart to LocalInertial(...).run(...).
    inflows: list of (mask, (q_base, q_peak, t_peak_h, width_h)) or (mask, (t_s, q)) as a time series.
    Returns (snaps, result): snaps = [(t, h), ...] every out_every seconds,
    result = CaseResult (works with export_for_ui)."""
    if any(len(q) == 2 for _, q in inflows):
        kwargs.setdefault("table_hours", t_end / 3600)
    sim = LocalInertialGPU(z, dx, batch=1, inflow_masks=[m for m, _ in inflows], out_every=out_every, **kwargs)
    sim.set_case(0, n=n, inflows=[q for _, q in inflows], rain_mm_h=rain_mm_h, t_end=t_end)
    snaps = [(0.0, np.zeros((sim.ny, sim.nx)))]
    for _, t, _final in sim.run():
        snaps.append((t, np.array(sim.h[0])))
    return snaps, sim.case(0)
