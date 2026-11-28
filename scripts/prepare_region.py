#!/usr/bin/env python3
"""Prepare a region folder for run_event.py and generate_training_data.py --region: burn the river into the
DEM, find inflow and outlet edge, and turn land cover into Manning roughness. Uses the same preparation as
the scenario files (flood_modeling.scenario.prepare). Input files come from the data package (handover/flood_data).

Example (Ahr valley):
    python scripts/prepare_region.py data/ahr/ahr_dgm1_20m.tif --river data/ahr/ahr_river.geojson \
        --landcover data/ahr/ahr_worldcover_10m.tif --channel-depth 1 -o data/ahr/dgm1_20m

Output folder contents:
    dem.tif        elevation model with the burned-in river channel (same grid as the input)
    river.npy      river mask (bool)
    n.tif          Manning roughness (only with --landcover)
    region.json    inflow/outlet edges, slope, sources
    preview.png    terrain with river course

The river (GeoJSON line in flow direction) must enter the area once and leave it once.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from flood_modeling import save_raster
from flood_modeling.scenario import Scenario, prepare


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dem", help="elevation model (GeoTIFF, metric CRS)")
    p.add_argument("--river", required=True, help="river course: GeoJSON line in flow direction (or a river mask)")
    p.add_argument("--landcover", help="ESA WorldCover classes aligned with the DEM -> n.tif")
    p.add_argument("--channel-depth", type=float, default=1.0, help="lower the river channel by [m]")
    p.add_argument("-o", "--out", required=True)
    a = p.parse_args()

    rough = {"landcover": str(Path(a.landcover).resolve())} if a.landcover else 0.06
    sc = Scenario.from_dict(dict(terrain=dict(dem=str(Path(a.dem).resolve()), river=str(Path(a.river).resolve()),
                                              channel_depth_m=a.channel_depth),
                                 roughness=rough, inflow=dict(hydrograph=dict(q_peak_m3s=1.0))))
    pr = prepare(sc)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    save_raster(out / "dem.tif", pr.z, pr.profile)
    np.save(out / "river.npy", pr.river)
    import rasterio
    with rasterio.open(a.dem) as s:
        source = s.tags().get("source", Path(a.dem).name)
    attribution = ["River course: © OpenStreetMap contributors, ODbL", source]
    meta = dict(dem_file=str(a.dem), dem_source=source, river_file=str(a.river), dx=pr.profile["dx"],
                shape=list(pr.z.shape), crs=str(pr.profile["crs"]), inflow_side=pr.info["inflow_side"],
                outlet_side=pr.info["outlet_side"], bed_slope=pr.info["outlet_slope"],
                river_cells=int(pr.river.sum()), channel_depth_m=a.channel_depth, attribution=attribution)
    if a.landcover:
        # the region's roughness without the channel value (run_event sets the channel itself)
        from flood_modeling.roughness import MANNING_WORLDCOVER, manning_from_landcover_file
        save_raster(out / "n.tif", manning_from_landcover_file(a.landcover, pr.profile), pr.profile)
        meta["roughness"] = dict(source="ESA WorldCover 2021 v200", file=str(a.landcover), table=MANNING_WORLDCOVER)
        attribution.append("© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) "
                           "processed by ESA WorldCover consortium, CC BY 4.0")
    (out / "region.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(json.dumps({k: meta[k] for k in ("inflow_side", "outlet_side", "bed_slope", "river_cells")}))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ny, nx = pr.z.shape
    dx = pr.profile["dx"]
    ext = [0, nx * dx / 1000, 0, ny * dx / 1000]
    fig, ax = plt.subplots(figsize=(13, 13 * ny / nx + 1))
    im = ax.imshow(pr.z, cmap="terrain", extent=ext)
    ax.imshow(np.where(pr.river, 1, np.nan), cmap="cool", extent=ext, interpolation="nearest")
    ax.set_title(f"{source}: terrain with river (inflow {meta['inflow_side']}, outlet {meta['outlet_side']})")
    ax.set(xlabel="km", ylabel="km")
    plt.colorbar(im, ax=ax, label="elevation [m]", shrink=0.8)
    plt.tight_layout(); plt.savefig(out / "preview.png", dpi=90); plt.close()
    print(f"Written: {out}/dem.tif, river.npy, {'n.tif, ' if a.landcover else ''}region.json, preview.png")


if __name__ == "__main__":
    main()
