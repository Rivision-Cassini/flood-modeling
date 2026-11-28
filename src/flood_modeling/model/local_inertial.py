"""Model 2: time-dependent 2D model after Bates et al. (2010), like LISFLOOD-FP.

Local inertial scheme with smoothing after de Almeida et al. (2012).
Conventions: see flood_modeling.model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ._numba_kernel import HAVE_NUMBA
from .common import G

if HAVE_NUMBA:
    from ._numba_kernel import _step_kernel


@dataclass
class Inflow:
    mask: np.ndarray                  # cells over which the inflow is distributed
    Q: Callable[[float], float]       # Q(t) in m³/s, t in s


@dataclass
class LocalInertial:
    z: np.ndarray
    dx: float
    n: float | np.ndarray = 0.035                   # Manning roughness (scalar or raster)
    boundary: dict = field(default_factory=lambda: dict(N="closed", S="closed", W="closed", E="open"))
    outlet_slope: float = 0.001                     # slope beyond open boundaries
    inflows: list = field(default_factory=list)
    rain_mm_h: float | Callable[[float], float] = 0.0
    h_min: float = 1e-3                             # minimum depth for flow [m]
    alpha: float = 0.5                              # CFL factor (0.7 oscillates in 2D)
    theta: float = 0.8                              # smoothing after de Almeida et al. (2012), 1 = off
    dt_max: float = 10.0
    wet_threshold: float = 0.1                      # depth above which a cell counts as flooded
    use_numba: bool = True                          # fast kernel, if numba is installed

    def __post_init__(self):
        z = np.asarray(self.z, float)
        ny, nx = self.ny, self.nx = z.shape
        wall = ~np.isfinite(z)
        self.valid = ~wall
        zz = np.where(wall, 0.0, z)

        # padded rasters with ghost cells at the boundary
        zp = np.pad(zz, 1, mode="edge")
        wallp = np.pad(wall, 1, constant_values=False)
        drop = self.outlet_slope * self.dx
        sides = {"N": (0, slice(1, -1)), "S": (-1, slice(1, -1)),
                 "W": (slice(1, -1), 0), "E": (slice(1, -1), -1)}
        for s, sl in sides.items():
            if self.boundary.get(s, "closed") == "open":
                zp[sl] -= drop                      # lower than the boundary cell -> water drains out
            else:
                wallp[sl] = True
        for c in [(0, 0), (0, -1), (-1, 0), (-1, -1)]:
            wallp[c] = True
        self.zp, self.wallp = zp, wallp

        n = np.broadcast_to(np.asarray(self.n, float), (ny, nx))
        n = np.where(np.isfinite(n), n, 0.035)
        np_ = np.pad(n, 1, mode="edge")
        self.n2x = (0.5 * (np_[1:-1, :-1] + np_[1:-1, 1:])) ** 2
        self.n2y = (0.5 * (np_[:-1, 1:-1] + np_[1:, 1:-1])) ** 2
        self.blockx = wallp[1:-1, :-1] | wallp[1:-1, 1:]
        self.blocky = wallp[:-1, 1:-1] | wallp[1:, 1:-1]

        self.hp = np.zeros_like(zp)
        self.qx = np.zeros((ny, nx + 1))
        self.qy = np.zeros((ny + 1, nx))
        self.t = 0.0
        self.V_in = 0.0
        self.V_out = 0.0
        self.h_max = np.zeros((ny, nx))
        self.t_arrival = np.full((ny, nx), np.nan)
        self.fast = self.use_numba and HAVE_NUMBA
        self.n2x = np.ascontiguousarray(self.n2x); self.n2y = np.ascontiguousarray(self.n2y)
        self.blockx = np.ascontiguousarray(self.blockx); self.blocky = np.ascontiguousarray(self.blocky)
        self._c = None                                  # wave + flow speed from the kernel

    # ------------------------------------------------------------------ properties
    @property
    def h(self):
        return self.hp[1:-1, 1:-1]

    @property
    def volume(self):
        return float(self.h.sum() * self.dx ** 2)

    def stable_dt(self):
        """dt = alpha * dx / max(|u| + sqrt(g h)), from wave and flow speed."""
        if self.fast and self._c is not None:
            return min(self.dt_max, self.alpha * self.dx / max(self._c, 1e-6))
        h = self.h
        hmax = float(h.max())
        if hmax < 0.01:
            return self.dt_max
        deep = h > 0.05                      # velocity only where it is meaningful
        umax = 0.0
        if deep.any():
            qmag = np.maximum(np.maximum(np.abs(self.qx[:, :-1]), np.abs(self.qx[:, 1:])),
                              np.maximum(np.abs(self.qy[:-1, :]), np.abs(self.qy[1:, :])))
            umax = float((qmag[deep] / h[deep]).max())
        c = np.array([np.sqrt(G * hmax) + umax])
        return min(self.dt_max, self.alpha * self.dx / float(c.max()))

    # ------------------------------------------------------------------ one time step
    def _smooth(self, q, axis):
        """q~ = theta*q_i + (1-theta)/2 * (q_{i-1} + q_{i+1}) along the flow direction."""
        if self.theta >= 1.0:
            return q
        qs = q.copy()
        if axis == 1:
            qs[:, 1:-1] = self.theta * q[:, 1:-1] + 0.5 * (1 - self.theta) * (q[:, :-2] + q[:, 2:])
        else:
            qs[1:-1, :] = self.theta * q[1:-1, :] + 0.5 * (1 - self.theta) * (q[:-2, :] + q[2:, :])
        return qs

    def _face_flux(self, q, eta_a, eta_b, z_a, z_b, n2, block, dt, axis):
        hf = np.maximum(eta_a, eta_b) - np.maximum(z_a, z_b)
        slope = (eta_b - eta_a) / self.dx
        hfc = np.maximum(hf, self.h_min)
        qt = self._smooth(q, axis)
        qn = (qt - G * hfc * dt * slope) / (1.0 + G * dt * n2 * np.abs(q) / hfc ** (7.0 / 3.0))
        qn[(hf <= self.h_min) | block] = 0.0
        return qn

    def step(self, dt):
        if self.fast:
            return self._step_fast(dt)
        dx, hp, zp = self.dx, self.hp, self.zp
        # open boundaries: copy the boundary cell's depth into the ghost cell (slope = outlet_slope)
        self._open_ghosts()
        eta = hp + zp

        qx = self._face_flux(self.qx, eta[1:-1, :-1], eta[1:-1, 1:], zp[1:-1, :-1], zp[1:-1, 1:],
                             self.n2x, self.blockx, dt, axis=1)
        qy = self._face_flux(self.qy, eta[:-1, 1:-1], eta[1:, 1:-1], zp[:-1, 1:-1], zp[1:, 1:-1],
                             self.n2y, self.blocky, dt, axis=0)

        # flux limiter: a cell cannot release more than it contains (mass-conserving)
        h = self.h
        out = (np.maximum(qx[:, 1:], 0) + np.maximum(-qx[:, :-1], 0)
               + np.maximum(qy[1:, :], 0) + np.maximum(-qy[:-1, :], 0)) * dt / dx
        f = np.ones_like(h)
        m = out > h
        f[m] = h[m] / out[m]
        fp = np.pad(f, 1, constant_values=0.0)      # ghost cells release nothing
        fx_l, fx_r = fp[1:-1, :-1], fp[1:-1, 1:]
        fy_t, fy_b = fp[:-1, 1:-1], fp[1:, 1:-1]
        qx = np.where(qx > 0, qx * fx_l, qx * fx_r)
        qy = np.where(qy > 0, qy * fy_t, qy * fy_b)

        # mass balance
        dh = (qx[:, :-1] - qx[:, 1:] + qy[:-1, :] - qy[1:, :]) * dt / dx
        h_new = h + dh
        self.V_out += (qx[:, -1].sum() - qx[:, 0].sum() + qy[-1, :].sum() - qy[0, :].sum()) * dt * dx

        self._sources(h_new, dt)
        h_new[h_new < 0] = 0.0                      # rounding residue only
        self.hp[1:-1, 1:-1] = h_new
        self.qx, self.qy = qx, qy
        self.t += dt
        np.maximum(self.h_max, h_new, out=self.h_max)
        newly = np.isnan(self.t_arrival) & (h_new > self.wet_threshold)
        self.t_arrival[newly] = self.t

    def _open_ghosts(self):
        hp, b = self.hp, self.boundary
        if b.get("E") == "open":
            hp[1:-1, -1] = hp[1:-1, -2]
        if b.get("W") == "open":
            hp[1:-1, 0] = hp[1:-1, 1]
        if b.get("N") == "open":
            hp[0, 1:-1] = hp[1, 1:-1]
        if b.get("S") == "open":
            hp[-1, 1:-1] = hp[-2, 1:-1]

    def _step_fast(self, dt):
        self._open_ghosts()
        vout, hmax, umax = _step_kernel(self.hp, self.zp, self.qx, self.qy, self.n2x, self.n2y,
                                        self.blockx, self.blocky, self.dx, dt, self.theta, self.h_min,
                                        self.h_max, self.t_arrival, self.t + dt, self.wet_threshold)
        self.V_out += vout
        self._sources(self.hp[1:-1, 1:-1], dt)
        self.t += dt
        self._c = np.sqrt(G * max(hmax, 0.01)) + umax

    def _sources(self, h, dt):
        """Add inflow and rain to the (interior) depth raster h."""
        dx = self.dx
        for inf in self.inflows:
            Q = float(inf.Q(self.t))
            k = inf.mask.sum()
            if Q > 0 and k:
                h[inf.mask] += Q * dt / (k * dx * dx)
                self.V_in += Q * dt
        rain = self.rain_mm_h(self.t) if callable(self.rain_mm_h) else self.rain_mm_h
        if rain:
            r = rain / 1000.0 / 3600.0 * dt
            h[self.valid] += r
            self.V_in += r * self.valid.sum() * dx * dx

    # ------------------------------------------------------------------ run
    def run(self, t_end, out_every=900.0, callback=None, verbose=True):
        """Run until t_end [s]. Every out_every seconds: callback(self) and a snapshot.
        Returns a list of (t, copy of h)."""
        snaps = [(self.t, self.h.copy())]
        t_next = self.t + out_every
        while self.t < t_end - 1e-9:
            dt = min(self.stable_dt(), t_next - self.t, t_end - self.t)
            self.step(dt)
            if self.t >= t_next - 1e-9:
                snaps.append((self.t, self.h.copy()))
                if callback:
                    callback(self)
                if verbose:
                    print(f"  t = {self.t / 3600:6.2f} h | max h = {self.h.max():5.2f} m | "
                          f"wet = {self.wet_area() / 1e6:6.3f} km² | mass error = {self.mass_error():.2e}")
                t_next += out_every
        return snaps

    def wet_area(self):
        return float((self.h > self.wet_threshold).sum() * self.dx ** 2)

    def mass_error(self):
        """Relative mass error (V_in - V_out - V_stored) / V_in."""
        if self.V_in <= 0:
            return 0.0
        return (self.V_in - self.V_out - self.volume) / self.V_in
