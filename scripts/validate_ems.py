#!/usr/bin/env python3
"""Compare a simulated flood extent with a Copernicus EMS flood map (Critical Success Index).

    python scripts/validate_ems.py results/ahr_dgm1_20m_2021 \
        --ems data/ahr/emsr517/EMSR517_AOI15_GRA_MONIT01_r1_RTP01_v3 --region data/ahr/dgm1_20m

Observed = EMS polygons "observedEventA" (Flooded area + Flood trace) plus the normal water bodies
(hydrographyA, rivers). The comparison covers only the EMS mapping area (areaOfInterestA).
Simulated wet = maximum depth > --threshold. Metrics per scenario:
    CSI = TP / (TP + FP + FN)     hit rate = TP / (TP + FN)     false alarm ratio = FP / (TP + FP)
    area ratio = simulated / observed
With --region, the CSI excluding the river channel itself is reported as well (the channel is always wet).
Writes validation.json and validation.png to the results folder.
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform_geom


def load_polys(path, crs, keep=None):
    d = json.loads(Path(path).read_text())
    geoms = []
    for f in d["features"]:
        if keep and not keep(f["properties"]):
            continue
        geoms.append(transform_geom("EPSG:4326", crs, f["geometry"]))
    return geoms


def scores(sim, obs, m):
    tp = np.sum(sim & obs & m); fp = np.sum(sim & ~obs & m); fn = np.sum(~sim & obs & m)
    return dict(csi=round(float(tp / max(tp + fp + fn, 1)), 3), hit_rate=round(float(tp / max(tp + fn, 1)), 3),
                false_alarm=round(float(fp / max(tp + fp, 1)), 3), area_ratio=round(float((tp + fp) / max(tp + fn, 1)), 3))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", help="results folder from run_event.py (subfolders q*/max_depth.tif)")
    p.add_argument("--ems", required=True, help="unpacked EMS vector package")
    p.add_argument("--region", help="region folder (for the river mask)")
    p.add_argument("--threshold", type=float, default=0.1, help="depth [m] from which a cell counts as simulated wet")
    a = p.parse_args()

    run = Path(a.run)
    scen = sorted(d for d in run.iterdir() if (d / "max_depth.tif").exists())
    with rasterio.open(scen[0] / "max_depth.tif") as s:
        crs, trans, shape = s.crs, s.transform, s.shape
    one = lambda pat: glob.glob(str(Path(a.ems) / pat))[0]  # noqa: E731
    burn = lambda g: rasterize(g, out_shape=shape, transform=trans, all_touched=False).astype(bool) if g else np.zeros(shape, bool)  # noqa: E731
    aoi = burn(load_polys(one("*areaOfInterestA*.json"), crs))
    flooded = burn(load_polys(one("*observedEventA*.json"), crs))
    water = burn(load_polys(one("*hydrographyA*.json"), crs, keep=lambda pr: "River" in str(pr.get("obj_type"))))
    obs = flooded | water
    river = np.load(Path(a.region) / "river.npy") if a.region else np.zeros(shape, bool)
    dx = abs(trans.a)
    print(f"Comparison area {aoi.sum() * dx * dx / 1e6:.1f} km², observed wet {(obs & aoi).sum() * dx * dx / 1e6:.2f} km²")

    res = {}
    sims = {}
    for d in scen:
        with rasterio.open(d / "max_depth.tif") as s:
            h = s.read(1, masked=True).filled(0)
        sim = h > a.threshold
        sims[d.name] = sim
        r = scores(sim, obs, aoi)
        r["csi_without_channel"] = scores(sim, obs, aoi & ~river)["csi"]
        r["sim_km2"] = round(float((sim & aoi).sum() * dx * dx / 1e6), 2)
        res[d.name] = r
        print(f"  {d.name}: CSI {r['csi']:.3f} (without channel {r['csi_without_channel']:.3f}) | hit rate {r['hit_rate']:.2f} "
              f"| false alarm ratio {r['false_alarm']:.2f} | area sim/obs {r['area_ratio']:.2f}")
    meta = dict(ems=str(a.ems), threshold_m=a.threshold, observed_km2=round(float((obs & aoi).sum() * dx * dx / 1e6), 2),
                aoi_km2=round(float(aoi.sum() * dx * dx / 1e6), 2), scenarios=res,
                note="Observation: Copernicus EMS Rapid Mapping (photo interpretation), not complete over the whole area")
    (run / "validation.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    rows, cols = np.where(aoi)
    r0, r1, c0, c1 = max(rows.min() - 10, 0), rows.max() + 10, max(cols.min() - 10, 0), cols.max() + 10
    best = max(res, key=lambda k: res[k]["csi"])
    sim = sims[best]
    cat = np.zeros(shape, np.uint8)
    cat[sim & obs] = 1; cat[sim & ~obs] = 2; cat[~sim & obs] = 3
    cat[~aoi] = 0
    with rasterio.open(Path(a.region) / "dem.tif") if a.region else rasterio.open(scen[0] / "max_depth.tif") as s:
        bg = s.read(1, masked=True).filled(np.nan)
    fig, ax = plt.subplots(figsize=(13, 6.5))
    ax.imshow(bg[r0:r1, c0:c1], cmap="Greys_r", alpha=0.5)
    ax.imshow(np.where(cat > 0, cat, np.nan)[r0:r1, c0:c1], cmap=ListedColormap(["#2a78d6", "#eb6834", "#e8b500"]),
              vmin=0.5, vmax=3.5, interpolation="nearest")
    ax.contour(aoi[r0:r1, c0:c1], levels=[0.5], colors="k", linewidths=0.6)
    import matplotlib.patches as mp
    ax.legend(handles=[mp.Patch(color="#2a78d6", label="hit (both wet)"),
                       mp.Patch(color="#eb6834", label="wet in simulation only"),
                       mp.Patch(color="#e8b500", label="wet in Copernicus EMS only")], loc="lower right")
    rb = res[best]
    ax.set_title(f"{best}: simulation vs. Copernicus EMS EMSR517 | CSI {rb['csi']:.2f}, hit rate {rb['hit_rate']:.2f}, "
                 f"false alarm ratio {rb['false_alarm']:.2f}", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout(); plt.savefig(run / "validation.png", dpi=110); plt.close()
    print(f"Written: {run / 'validation.json'}, {run / 'validation.png'}")


if __name__ == "__main__":
    main()
