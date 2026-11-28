"""Fast time-step kernel for LocalInertial (Numba). Without Numba, HAVE_NUMBA = False."""
from __future__ import annotations

import numpy as np

from .common import G

try:
    import numba as _nb
    HAVE_NUMBA = True
except ImportError:  # without Numba everything still runs, just slower
    HAVE_NUMBA = False

# All fast-math optimisations except "no NaN/Inf": the kernel checks t_arr for NaN (still dry).
# With fastmath=True, np.isnan would always be False and the arrival time would stay empty.
_FASTMATH = {"nsz", "arcp", "contract", "afn", "reassoc"}

if HAVE_NUMBA:
    @_nb.njit(cache=True, fastmath=_FASTMATH)
    def _flux(q, qt, eta_a, eta_b, z_a, z_b, n2, dt, dx, hmin):
        hf = max(eta_a, eta_b) - max(z_a, z_b)
        if hf <= hmin:
            return 0.0
        slope = (eta_b - eta_a) / dx
        return (qt - G * hf * dt * slope) / (1.0 + G * dt * n2 * abs(q) / hf ** (7.0 / 3.0))

    @_nb.njit(parallel=True, cache=True, fastmath=_FASTMATH)
    def _step_kernel(hp, zp, qx, qy, n2x, n2y, blockx, blocky, dx, dt, theta, hmin,
                     h_max, t_arr, t_new, wet_thr):
        ny = hp.shape[0] - 2
        nx = hp.shape[1] - 2
        qxo = qx.copy()
        qyo = qy.copy()
        w = 0.5 * (1.0 - theta)
        # Fluxes on vertical edges
        for i in _nb.prange(ny):
            for j in range(nx + 1):
                if blockx[i, j]:
                    qx[i, j] = 0.0
                    continue
                q = qxo[i, j]
                qt = theta * q + w * (qxo[i, j - 1] + qxo[i, j + 1]) if 0 < j < nx else q
                qx[i, j] = _flux(q, qt, hp[i + 1, j] + zp[i + 1, j], hp[i + 1, j + 1] + zp[i + 1, j + 1],
                                 zp[i + 1, j], zp[i + 1, j + 1], n2x[i, j], dt, dx, hmin)
        # Fluxes on horizontal edges
        for i in _nb.prange(ny + 1):
            for j in range(nx):
                if blocky[i, j]:
                    qy[i, j] = 0.0
                    continue
                q = qyo[i, j]
                qt = theta * q + w * (qyo[i - 1, j] + qyo[i + 1, j]) if 0 < i < ny else q
                qy[i, j] = _flux(q, qt, hp[i, j + 1] + zp[i, j + 1], hp[i + 1, j + 1] + zp[i + 1, j + 1],
                                 zp[i, j + 1], zp[i + 1, j + 1], n2y[i, j], dt, dx, hmin)
        # Limiter: a cell releases at most what it holds
        f = np.ones((ny + 2, nx + 2))
        f[0, :] = 0.0; f[-1, :] = 0.0; f[:, 0] = 0.0; f[:, -1] = 0.0
        for i in _nb.prange(ny):
            for j in range(nx):
                out = (max(qx[i, j + 1], 0.0) + max(-qx[i, j], 0.0)
                       + max(qy[i + 1, j], 0.0) + max(-qy[i, j], 0.0)) * dt / dx
                h = hp[i + 1, j + 1]
                if out > h:
                    f[i + 1, j + 1] = h / out
        for i in _nb.prange(ny):
            for j in range(nx + 1):
                q = qx[i, j]
                qx[i, j] = q * f[i + 1, j] if q > 0 else q * f[i + 1, j + 1]
        for i in _nb.prange(ny + 1):
            for j in range(nx):
                q = qy[i, j]
                qy[i, j] = q * f[i, j + 1] if q > 0 else q * f[i + 1, j + 1]
        # Mass balance, statistics, values for the time-step criterion
        hrow = np.zeros(ny)
        urow = np.zeros(ny)
        for i in _nb.prange(ny):
            hm = 0.0
            um = 0.0
            for j in range(nx):
                h = hp[i + 1, j + 1] + (qx[i, j] - qx[i, j + 1] + qy[i, j] - qy[i + 1, j]) * dt / dx
                if h < 0.0:
                    h = 0.0
                hp[i + 1, j + 1] = h
                if h > h_max[i, j]:
                    h_max[i, j] = h
                if h > wet_thr and np.isnan(t_arr[i, j]):
                    t_arr[i, j] = t_new
                if h > hm:
                    hm = h
                if h > 0.05:
                    qm = max(max(abs(qx[i, j]), abs(qx[i, j + 1])), max(abs(qy[i, j]), abs(qy[i + 1, j])))
                    if qm / h > um:
                        um = qm / h
            hrow[i] = hm
            urow[i] = um
        vout = 0.0
        for i in range(ny):
            vout += qx[i, nx] - qx[i, 0]
        for j in range(nx):
            vout += qy[ny, j] - qy[0, j]
        return vout * dt * dx, hrow.max(), urow.max()
