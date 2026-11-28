"""ML emulator: parameters -> map of maximum water depth in milliseconds.

Approach (reduced-order model):
  1. Target: water surface eta = z + h (spatially smooth) instead of depth h (drops to 0 at the shoreline).
     For dry cells the water surface of the nearest wet cell is extended and
     capped at the ground elevation: eta_dry = min(eta_nearest_wet, z).
     Depth is then recovered exactly via the terrain: h = max(0, eta - z).
  2. PCA:  eta ≈ mu + sum_k a_k * phi_k
  3. Regressor theta -> (a_1 ... a_K): Gaussian process ("gp"), neural network ("mlp")
     or ensemble of neural networks ("mlp_ens").
  4. Uncertainty: GP standard deviation or ensemble spread -> sigma_eta per cell,
     giving the flood probability P(wet) = Phi((eta - z - h_thr) / sigma).

Valid only for the trained region and within the trained parameter ranges.
"""
from __future__ import annotations

import time

import numpy as np
from scipy import ndimage
from scipy.special import ndtr  # standard normal CDF


def csi(h_true, h_pred, thr=0.1):
    """Critical Success Index of the flooded area: TP / (TP + FP + FN)."""
    t, p = h_true > thr, h_pred > thr
    tp = np.sum(t & p)
    den = tp + np.sum(~t & p) + np.sum(t & ~p)
    return float(tp / den) if den else 1.0


def wse_field(h, z, wet_thr=0.02):
    """Smooth water surface field from a depth map (see module docstring)."""
    wet = h > wet_thr
    eta = np.where(wet, z + h, np.nan)
    if wet.any() and (~wet).any():
        _, (ii, jj) = ndimage.distance_transform_edt(~wet, return_indices=True)
        ext = eta[ii, jj]
        eta = np.where(wet, eta, np.minimum(ext, z))
    elif not wet.any():
        eta = z.copy()
    return eta


class FloodEmulator:
    def __init__(self, n_components=16, model="gp", target="wse", hidden=(64, 64), n_members=5,
                 log_inputs=True, seed=0):
        self.k = n_components
        self.model_type = model
        self.target = target
        self.hidden = hidden
        self.n_members = n_members
        self.log_inputs = log_inputs
        self.seed = seed
        self.sigma_scale = 1.0          # calibration factor for the uncertainty (see calibration_factor)

    # ------------------------------------------------------------------ features
    def _features(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        F = np.log(X) if self.log_inputs else X
        return (F - self.f_mu) / self.f_sd

    def _make_mlp(self, seed):
        from sklearn.neural_network import MLPRegressor
        return MLPRegressor(hidden_layer_sizes=self.hidden, activation="tanh", alpha=1e-4,
                            learning_rate_init=3e-3, max_iter=20000, tol=1e-7,
                            n_iter_no_change=200, random_state=seed)

    # ------------------------------------------------------------------ training
    def fit(self, X, H, z=None, valid=None, names=None):
        X = np.asarray(X, float)
        H = np.asarray(H, float)
        n, ny, nx = H.shape
        self.shape, self.names = (ny, nx), names
        self.valid = valid if valid is not None else np.ones((ny, nx), bool)
        self.x_min, self.x_max = X.min(0), X.max(0)
        wet = H > 0.01
        self.active = wet.any(axis=0) & self.valid
        self.always_wet = wet.all(axis=0) & self.valid      # river: anchor for connectivity

        if self.target == "wse":
            if z is None:
                raise ValueError("target='wse' requires the elevation raster z")
            self.z = np.asarray(z, float)
            Y = np.stack([wse_field(h, self.z)[self.active] for h in H])
        else:
            self.z = None if z is None else np.asarray(z, float)
            Y = H[:, self.active]

        F = np.log(X) if self.log_inputs else X
        self.f_mu, self.f_sd = F.mean(0), F.std(0) + 1e-12

        # PCA via SVD
        self.y_mu = Y.mean(0)
        _, S, Vt = np.linalg.svd(Y - self.y_mu, full_matrices=False)
        self.k = min(self.k, len(S))
        self.components = Vt[: self.k]
        self.explained = (S[: self.k] ** 2).sum() / (S ** 2).sum()
        A = (Y - self.y_mu) @ self.components.T
        self.a_mu, self.a_sd = A.mean(0), A.std(0) + 1e-12
        # PCA residual error (added to the uncertainty)
        resid = (Y - self.y_mu) - A @ self.components
        self.pca_var = resid.var(0)
        An = (A - self.a_mu) / self.a_sd
        Fx = self._features(X)

        if self.model_type == "mlp":
            self.regs = [self._make_mlp(self.seed).fit(Fx, An)]
        elif self.model_type == "mlp_ens":
            self.regs = [self._make_mlp(self.seed + m).fit(Fx, An) for m in range(self.n_members)]
        elif self.model_type == "gp":
            from sklearn.gaussian_process import GaussianProcessRegressor
            from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
            d = Fx.shape[1]
            # one GP per component: separate smoothness/length scales for each pattern
            self.regs = []
            for k in range(self.k):
                kern = ConstantKernel(1.0) * RBF(length_scale=np.ones(d), length_scale_bounds=(1e-2, 1e3)) \
                    + WhiteKernel(1e-4, noise_level_bounds=(1e-8, 1e-1))
                self.regs.append(GaussianProcessRegressor(kern, normalize_y=True, n_restarts_optimizer=2,
                                                          random_state=self.seed).fit(Fx, An[:, k]))
        else:
            raise ValueError("model must be 'gp', 'mlp' or 'mlp_ens'")
        return self

    # ------------------------------------------------------------------ coefficients
    def _coeffs(self, X):
        """Mean and standard deviation of the PCA coefficients (n, k)."""
        Fx = self._features(X)
        if self.model_type == "gp":
            ms = [r.predict(Fx, return_std=True) for r in self.regs]
            mu = np.stack([m for m, _ in ms], axis=1)
            sd = np.stack([s for _, s in ms], axis=1)
        else:
            P = np.stack([np.atleast_2d(r.predict(Fx)).reshape(len(Fx), -1) for r in self.regs])
            mu = P.mean(0)
            sd = P.std(0) if len(self.regs) > 1 else np.zeros_like(mu)
        return mu * self.a_sd + self.a_mu, sd * self.a_sd

    # ------------------------------------------------------------------ prediction
    def predict(self, X, min_depth=0.02, connected=True, return_uncertainty=False, wet_thr=0.1):
        """Map(s) of maximum depth. With return_uncertainty=True, also a dict with
        sigma (uncertainty of the water surface or depth, 1 standard deviation) and
        p_wet (probability that the depth is > wet_thr)."""
        single = np.asarray(X).ndim == 1
        A, Asd = self._coeffs(X)
        Y = self.y_mu + A @ self.components
        n = len(Y)
        depth = np.zeros((n,) + self.shape, np.float32)
        if self.target == "wse":
            depth[:, self.active] = np.maximum(Y - self.z[self.active], 0.0)
        else:
            depth[:, self.active] = np.maximum(Y, 0.0)
        depth[depth < min_depth] = 0.0
        if connected:
            for i in range(n):
                lab, _ = ndimage.label(depth[i] > 0)
                keep = np.unique(lab[self.always_wet])
                depth[i][~np.isin(lab, keep[keep > 0])] = 0.0
        depth[:, ~self.valid] = np.nan
        if not return_uncertainty:
            return depth[0] if single else depth

        # uncertainty: treat components as independent + PCA residual variance
        var = (Asd ** 2) @ (self.components ** 2) + self.pca_var
        sig = np.sqrt(var) * self.sigma_scale
        sigma = np.zeros((n,) + self.shape, np.float32)
        p_wet = np.zeros((n,) + self.shape, np.float32)
        sigma[:, self.active] = sig
        base = Y - (self.z[self.active] if self.target == "wse" else 0.0)  # = predicted depth (unclipped)
        p_wet[:, self.active] = ndtr((base - wet_thr) / np.maximum(sig, 1e-6))
        sigma[:, ~self.valid] = np.nan
        p_wet[:, ~self.valid] = np.nan
        unc = dict(sigma=sigma, p_wet=p_wet, in_domain=self.in_domain(X),
                   max_sigma=np.nanmax(np.where(depth > 0, sigma, 0), axis=(1, 2)))
        if single:
            return depth[0], {k: (v[0] if hasattr(v, "__len__") else v) for k, v in unc.items()}
        return depth, unc

    def residual_ratios(self, X, H, thr=0.1):
        """|error| / sigma on wet cells (for calibration)."""
        old, self.sigma_scale = self.sigma_scale, 1.0
        P, U = self.predict(X, return_uncertainty=True)
        self.sigma_scale = old
        r = []
        for h, p, s in zip(H, P, U["sigma"]):
            p = np.nan_to_num(p)
            wet = (h > thr) & (p > thr) & self.valid
            r.append(np.abs(p - h)[wet] / np.maximum(s[wet], 1e-6))
        return np.concatenate(r) if r else np.array([])

    @staticmethod
    def calibration_factor(ratios, target=0.95, k=2.0):
        """Factor c such that P(|error| <= k * c * sigma) = target. Never less than 1."""
        if len(ratios) == 0:
            return 1.0
        return max(1.0, float(np.quantile(ratios, target)) / k)

    def in_domain(self, X):
        """True if all parameters lie within the training range."""
        X = np.atleast_2d(np.asarray(X, float))
        return np.all((X >= self.x_min) & (X <= self.x_max), axis=1)

    def reconstruct(self, H):
        """Best possible map with K components (upper bound on accuracy)."""
        H = np.asarray(H, float)
        out = np.zeros_like(H)
        for i, h in enumerate(H):
            y = wse_field(h, self.z)[self.active] if self.target == "wse" else h[self.active]
            a = (y - self.y_mu) @ self.components.T
            r = self.y_mu + a @ self.components
            out[i][self.active] = np.maximum(r - (self.z[self.active] if self.target == "wse" else 0), 0)
        return out

    # ------------------------------------------------------------------ evaluation
    def evaluate(self, X, H, thr=0.1):
        t0 = time.time()
        P, U = self.predict(X, return_uncertainty=True)
        dt = (time.time() - t0) / len(P)
        R = self.reconstruct(H)
        res = dict(rmse=[], rmse_pca=[], csi=[], csi_pca=[], max_err=[], coverage95=[], brier=[])
        for i, (h, p, r) in enumerate(zip(H, P, R)):
            p = np.nan_to_num(p)
            m = ((h > thr) | (p > thr)) & self.valid
            err = (p - h)[m]
            res["rmse"].append(float(np.sqrt(np.mean(err ** 2))) if m.any() else 0.0)
            res["rmse_pca"].append(float(np.sqrt(np.mean((r - h)[m] ** 2))) if m.any() else 0.0)
            res["csi"].append(csi(h, p, thr))
            res["csi_pca"].append(csi(h, r, thr))
            res["max_err"].append(float(np.abs(p - h)[self.valid].max()))
            # calibration: fraction of wet cells whose error lies within ±2 sigma (ideally ~95 %)
            wet = (h > thr) & (p > thr) & self.valid
            s = U["sigma"][i][wet]
            res["coverage95"].append(float(np.mean(np.abs((p - h)[wet]) <= 2 * s)) if wet.any() else 1.0)
            # Brier score of the flood probability (0 = perfect) on active cells
            act = self.active
            res["brier"].append(float(np.mean((U["p_wet"][i][act] - (h[act] > thr)) ** 2)))
        summary = {k: float(np.mean(v)) for k, v in res.items()}
        summary["ms_per_map"] = dt * 1000
        return summary, res

    # ------------------------------------------------------------------ save / load
    def save(self, path):
        import joblib
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path):
        import joblib
        return joblib.load(path)
