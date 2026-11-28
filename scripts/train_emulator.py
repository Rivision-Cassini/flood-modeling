#!/usr/bin/env python3
"""Train the emulator, choose the variant by cross-validation, calibrate the uncertainty
and evaluate honestly on held-out test cases.

    python scripts/train_emulator.py training/floodplain_20m -o models/emulator_floodplain_20m.joblib

Procedure:
  1. Set aside test cases (only looked at at the very end).
  2. On the training cases: k-fold cross-validation of all variants
     (target depth/wse x model gp/mlp_ens) -> best variant by CSI,
     uncertainty calibration factor from the cross-validation errors.
  3. Fit the best variant on all training cases, evaluate on the test cases, save.
"""
import argparse
import warnings
from pathlib import Path

import numpy as np

from flood_emulator.dataset import load_dataset, load_terrain
from flood_emulator.emulator import FloodEmulator

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", module="sklearn")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", nargs="+", help="training data folder(s); several folders are merged")
    p.add_argument("-o", "--out", default="emulator.joblib")
    p.add_argument("-k", type=int, default=12, help="number of PCA components")
    p.add_argument("--variants", default="depth:gp,wse:gp,depth:mlp_ens,wse:mlp_ens",
                   help="candidates as target:model, comma-separated")
    p.add_argument("--folds", type=int, default=4)
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--no-plots", action="store_true")
    a = p.parse_args()

    X, H, names, valid = load_dataset(a.data)
    z = load_terrain(a.data)
    variants = [tuple(v.split(":")) for v in a.variants.split(",")]
    if z is None:
        variants = [v for v in variants if v[0] != "wse"]
        print("Note: no z.npy in the dataset -> only variants with target 'depth'")
    n = len(X)
    rng = np.random.default_rng(1)
    idx = rng.permutation(n)
    nt = max(1, int(round(a.test_frac * n)))
    te, tr = idx[:nt], idx[nt:]
    print(f"{n} cases: {len(tr)} training, {len(te)} test | parameters: {names} | grid {H.shape[1:]}\n")

    # ---------------------------------------------------------- cross-validation on the training cases
    folds = np.array_split(tr, a.folds)
    cv = {}
    print(f"Cross-validation ({a.folds}-fold, training cases only):")
    for target, model in variants:
        csis, rmses, ratios = [], [], []
        for f in folds:
            fit_idx = np.setdiff1d(tr, f)
            em = FloodEmulator(n_components=a.k, model=model, target=target).fit(X[fit_idx], H[fit_idx], z, valid, names)
            _, per = em.evaluate(X[f], H[f])
            csis += per["csi"]; rmses += per["rmse"]
            ratios.append(em.residual_ratios(X[f], H[f]))
        c = FloodEmulator.calibration_factor(np.concatenate(ratios))
        cv[(target, model)] = dict(csi=np.mean(csis), csi_min=np.min(csis), rmse=np.mean(rmses), scale=c)
        print(f"  {target:5s} {model:8s} | CSI {np.mean(csis):.3f} (worst {np.min(csis):.3f}) | "
              f"RMSE {np.mean(rmses) * 100:4.1f} cm | calibration factor σ x{c:.2f}")
    best = max(cv, key=lambda k: (cv[k]["csi"], -cv[k]["rmse"]))
    print(f"\n-> selected: target '{best[0]}', model '{best[1]}'")

    # ---------------------------------------------------------- final model + test
    em = FloodEmulator(n_components=a.k, model=best[1], target=best[0]).fit(X[tr], H[tr], z, valid, names)
    em.sigma_scale = cv[best]["scale"]
    s, per = em.evaluate(X[te], H[te])
    print(f"\nTest cases (never seen, {len(te)} cases):")
    print(f"  PCA explains {em.explained * 100:.2f} % with {em.k} components")
    print(f"  RMSE depth:        {s['rmse'] * 100:.1f} cm   (PCA limit: {s['rmse_pca'] * 100:.1f} cm)")
    print(f"  CSI flood extent:  {s['csi']:.3f}     (PCA limit: {s['csi_pca']:.3f})")
    print(f"  max error:         {s['max_err']:.2f} m (mean over test cases)")
    print(f"  uncertainty:       {s['coverage95'] * 100:.1f} % of errors within ±2σ (ideal 95 %)")
    print(f"  Brier score P(wet): {s['brier']:.4f} (0 = perfect)")
    print(f"  time per map:      {s['ms_per_map']:.2f} ms")
    em.save(a.out)
    print(f"\nSaved: {a.out}")

    if not a.no_plots:
        plots(em, X[te], H[te], per, names, valid, a.out)


def plots(em, Xt, Ht, per, names, valid, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pdir = Path(str(Path(out).with_suffix("")) + "_plots")
    pdir.mkdir(exist_ok=True)

    # 1) three test cases: simulation, emulator, difference
    order = np.argsort(Xt[:, names.index("q_peak")])
    pick = [order[0], order[len(order) // 2], order[-1]]
    P = em.predict(Xt[pick])
    fig, axs = plt.subplots(3, 3, figsize=(15, 9.5))
    for r, (j, pm) in enumerate(zip(pick, P)):
        h = Ht[j]
        lab = ", ".join(f"{k}={v:.3g}" for k, v in zip(names, Xt[j]))
        for c, (img, title, cmap, vmin, vmax) in enumerate([
                (np.where(h > 0.02, h, np.nan), f"Simulation\n{lab}", "Blues", 0, 4),
                (np.where(pm > 0.02, pm, np.nan), f"Emulator (CSI {per['csi'][j]:.2f})", "Blues", 0, 4),
                (np.where(valid, np.nan_to_num(pm) - h, np.nan), f"Difference (RMSE {per['rmse'][j] * 100:.1f} cm)",
                 "RdBu_r", -0.5, 0.5)]):
            ax = axs[r, c]
            im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_title(title, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
            plt.colorbar(im, ax=ax, shrink=0.75, label="m")
    plt.tight_layout(); plt.savefig(pdir / "test_cases.png", dpi=105); plt.close()

    # 2) uncertainty for the hardest test case
    j = int(np.argmin(per["csi"]))
    d, u = em.predict(Xt[j], return_uncertainty=True)
    h = Ht[j]
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.3))
    for ax, (img, title, cmap, vmin, vmax, lab) in zip(axs, [
            (np.where(d > 0.02, d, np.nan), "Emulator: depth", "Blues", 0, 3, "m"),
            (np.where(em.active, u["sigma"], np.nan), "Uncertainty σ (1 std. dev.)", "magma_r", 0, 0.3, "m"),
            (np.where(em.active, u["p_wet"], np.nan), "P(depth > 10 cm)\nblack: simulation", "RdYlBu_r", 0, 1, "")]):
        im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=10)
        plt.colorbar(im, ax=ax, shrink=0.8, label=lab)
    axs[2].contour(h > 0.1, levels=[0.5], colors="k", linewidths=0.8)
    fig.suptitle("Hardest test case: " + ", ".join(f"{k}={v:.3g}" for k, v in zip(names, Xt[j]))
                 + f" | CSI {per['csi'][j]:.2f}", fontsize=10)
    plt.tight_layout(); plt.savefig(pdir / "uncertainty.png", dpi=105); plt.close()
    print(f"Figures: {pdir}/")


if __name__ == "__main__":
    main()
