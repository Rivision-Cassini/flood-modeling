# flood-modeling

2D flood simulation on elevation rasters (GeoTIFF), built for the CASSINI Hackathon.

![Simulated flood in the Ahr valley, July 2021 scenario (950 m³/s), on the DGM1 terrain](docs/pitch/ahr_flood_clean.png)

- **Bathtub model** with connectivity (`bathtub`): fast, final state only
- **Local inertial model** (`LocalInertial`) after Bates et al. (2010) with the smoothing of de Almeida et al.
  (2012), the scheme used by LISFLOOD-FP: time-dependent and mass-conserving
- **GPU version** (`LocalInertialGPU`, Apple Silicon via MLX): many scenarios at once
- **ML emulator** (`FloodEmulator`): maximum-depth maps in about 1 ms, with uncertainty
- **Real regions**: DEM tiles, river course from OpenStreetMap, roughness from ESA WorldCover, validation against
  Copernicus EMS flood maps, inflow from EFAS
- **Export for the UI**: one depth GeoTIFF per time step, maximum depth, arrival time, `result.json`

## Repository layout

```
src/flood_modeling/      the flood simulation package
  scenario.py            scenario files: Scenario, simulate(), Result
  cli.py                 command line flood-sim
  model/                 the flood models, one file each (see below)
  terrain.py             river course into the DEM, channel burning
  roads.py               flooded roads: road lines (OSM) cut to the parts in water, with depth and time
  roughness.py           Manning roughness from land cover classes
src/flood_emulator/      ML emulator (PCA + Gaussian process / MLP ensemble) and its training data
scripts/                 command-line tools for the Ahr workflow, training and validation (all have --help)
tests/run_tests.py       physics, scenario and GPU tests
docs/scenario_format.md  reference of the scenario file format
examples/scenarios/      example scenario files
examples/floodplain_ui/  complete UI export of the floodplain test raster (29 time steps)
examples/frontend/       one backend request and its flood extent polygons (for the frontend)
data/test_rasters/       three synthetic test rasters + description
data/ahr/                Ahr valley (July 2021 flood): DEMs, river, land cover, EMS flood map
handover/flood_data/     data package (DEM, DGM1, OSM river, WorldCover, EFAS, EMS) for the data team
models/                  trained emulators (*.joblib)
results/, training/      generated output (not versioned)
```

Models in `src/flood_modeling/model/`:

| File | Content |
|---|---|
| `bathtub.py` | bathtub model `bathtub` |
| `local_inertial.py` | 2D model `LocalInertial` and `Inflow` |
| `_numba_kernel.py` | fast time-step kernel for `LocalInertial` (optional, Numba) |
| `local_inertial_gpu.py` | `LocalInertialGPU`, `simulate_gpu`: the same model on the Mac GPU (MLX) |
| `common.py` | constants, inflow curves (`hydrograph`, `constant`), `edge_cells`, `modify_terrain` |
| `raster_io.py` | `load_dem`, `save_raster`, `export_for_ui` |

Everything is importable from the package: `from flood_modeling import LocalInertial, bathtub`.

## Installation

```bash
pip install -e ".[fast]"      # with Numba (recommended, about 3x faster)
pip install -e ".[dev]"       # plus matplotlib, scikit-learn for the tests and emulator (and MLX on Apple Silicon)
pip install -e ".[gpu]"       # only the Mac GPU version (MLX, Apple Silicon)
```

## Scenario files (input format)

The simplest way to run the model: describe the run in one JSON file and pass it to the program.

```json
{
  "version": 1,
  "name": "Ahr July 2021, peak 950 m3/s",
  "terrain": {"dem": "../../data/ahr/ahr_dgm1_20m.tif", "river": "../../data/ahr/ahr_river.geojson"},
  "roughness": {"landcover": "../../data/ahr/ahr_worldcover_10m.tif"},
  "inflow": {"hydrograph": {"q_peak_m3s": 950, "q_base_m3s": 20, "t_peak_h": 8, "width_h": 3}},
  "modifications": [],
  "simulation": {"duration_h": 20, "output_every_min": 15},
  "output": {"dir": "../../results/scenarios/ahr_2021_950"}
}
```

```bash
flood-sim examples/scenarios/ahr_2021_950.json            # or: python -m flood_modeling <file>
flood-sim examples/scenarios/*.json                       # several at once
flood-sim my_scenario.json --check                        # validate only
```

```python
from flood_modeling.scenario import Scenario, simulate
result = simulate(Scenario.from_json("examples/scenarios/ahr_2021_950.json"))
result.summary()        # flooded area, max depth, mass error, run time
result.export()         # UI files into output.dir
```

- `terrain`: DEM (GeoTIFF, metric CRS) and river (GeoJSON line in flow direction, or a river mask)
- `roughness`: a number, a Manning raster, or ESA WorldCover classes
- `inflow`: bell-shaped `hydrograph`, a `csv` file (`time_h,q_m3s`, e.g. from EFAS) or an inline `series`
- `modifications`: raise, lower or set the terrain inside polygons (sandbags, walls, dike breach, blocked bridge)
- `output`: folder for the results; `polygons` sets the depth thresholds of the flood extent polygons

**Full reference with all fields and defaults: [docs/scenario_format.md](docs/scenario_format.md).**
Examples: [examples/scenarios/](examples/scenarios/). The input data (DEM, river GeoJSON, WorldCover, EFAS CSV)
comes from the separate data package in `handover/flood_data/`.

## Quick start (Python API)

```python
import numpy as np
from flood_modeling import load_dem, LocalInertial, Inflow, hydrograph, edge_cells, export_for_ui

z, prof = load_dem("data/test_rasters/02_floodplain.tif")
river = np.load("data/test_rasters/02_river_mask.npy")

sim = LocalInertial(
    z, prof["dx"],
    n=np.where(river, 0.03, 0.04),                       # Manning roughness (number or raster)
    boundary=dict(N="closed", S="closed", W="closed", E="open"),
    outlet_slope=0.0015,
    inflows=[Inflow(edge_cells(river, "W"), hydrograph(60, 600, t_peak_h=2.5, width_h=1.0))],
)
snaps = sim.run(t_end=7 * 3600, out_every=900)           # snapshot every 15 min
export_for_ui("results/example/", prof, snaps, sim, scenario={"q_peak_m3s": 600})
```

Scenarios such as a dike breach or sandbags: change the terrain before the run with
`modify_terrain(z, mask, dz=...)`.

### UI export format

`export_for_ui` writes into one folder:

- `depth_tXXXXXmin.tif`: water depth per time step in m (dry = NoData), same grid and CRS as the DEM
- `max_depth.tif`, `arrival_time_min.tif` (first time with more than `wet_threshold` m of water)
- `flood_extent.geojson`: polygons (WGS84) enclosing the flooded area, one zone per depth threshold, e.g. as the
  closed / evacuation area for maps and routing (written by scenario runs and `run_event.py`)
- `result.json`: `crs`, `dx_m`, `bounds`, `bounds_wgs84` (for the map), `wet_threshold_m`, `mass_error`,
  `scenario` (free-form parameters) and `steps` with `t_s`, `file`, `wet_area_km2`, `volume_m3`, `max_depth_m`

## GPU (Apple Silicon)

On a Mac with an M chip, `LocalInertialGPU` runs the same simulation on the GPU with MLX, many cases at once.
When a case finishes, the next one moves into its slot. Mainly meant for training data:

```bash
python scripts/generate_training_data.py data/test_rasters/02_floodplain.tif \
    --river data/test_rasters/02_river_mask.npy --coarsen 2 -n 200 -o training/floodplain_20m --gpu
```

A single run with snapshots, ready for `export_for_ui`:

```python
from flood_modeling import simulate_gpu
snaps, res = simulate_gpu(z, prof["dx"], 7 * 3600, n=np.where(river, 0.03, 0.04), outlet_slope=0.0015,
                          inflows=[(edge_cells(river, "W"), (60, 600, 2.5, 1.0))])  # q_base, q_peak, t_peak_h, width_h
export_for_ui("results/example_gpu/", prof, snaps, res)
```

An inflow can also be a time series `(t_s, q)` instead of the bell curve (e.g. discharge from EFAS).

- Same scheme and order of operations as the Numba kernel, but in float32 (the Mac GPU has no float64).
  Mass error about 1e-8 instead of 1e-15.
- Compared with the CPU (16 cases, floodplain test raster at 20 m): RMSE of the maximum depth 0.07 cm,
  CSI ≥ 0.9997. Larger differences (up to 28 cm) only in the 3 inflow cells where water is injected.
- Measured on an M1 Pro: 200 cases of the floodplain raster at 20 m in 7.6 min instead of 39 min with 8 CPU
  processes; a single run at 10 m in 32 s instead of 120 s. The emulator is just as good with GPU data.
- `--batch` sets how many cases run at once. Default: enough for 2–4 million cells per step (fastest measured).

## ML emulator

The emulator learns from many simulations of one region and then returns the maximum-depth map in
milliseconds, including uncertainty and flood probability.

**Approach:** PCA of the maps ($y \approx \mu + \sum_k a_k \varphi_k$) plus a regressor from the parameters to the
coefficients $a_k$. The training script compares these variants by cross-validation:

- target `depth` (water depth) or `wse` (water surface $\eta = z + h$, depth afterwards as $\max(0, \eta - z)$)
- model `gp` (one Gaussian process per component) or `mlp_ens` (ensemble of 5 neural networks)

**Uncertainty:** standard deviation $\sigma$ per cell (GP or ensemble spread, plus the PCA residual), calibrated by
cross-validation so that about 95 % of the errors fall within $\pm 2\sigma$. From this,
$P(\text{wet}) = \Phi\big((\hat h - 0.1\,\text{m}) / \sigma\big)$. Outside the training range `in_domain` is
False and $\sigma$ grows strongly: run the real simulation then.

```bash
# 1) training data, uses all cores (resumable: just restart after an interruption); much faster with --gpu
python scripts/generate_training_data.py data/test_rasters/02_floodplain.tif \
    --river data/test_rasters/02_river_mask.npy --coarsen 2 -n 200 -o training/floodplain_20m
# 2) compare variants, calibrate, evaluate on held-out test cases
python scripts/train_emulator.py training/floodplain_20m -o models/emulator_floodplain_20m.joblib
```

```python
from flood_emulator.emulator import FloodEmulator
em = FloodEmulator.load("models/emulator_floodplain_20m.joblib")
h_max = em.predict([800.0, 1.5, 0.04])                       # q_peak [m³/s], width_h [h], n_floodplain
h_max, u = em.predict([800.0, 1.5, 0.04], return_uncertainty=True)
u["sigma"], u["p_wet"], u["in_domain"], u["max_sigma"]
```

Floodplain test raster at 20 m, 200 cases (160 training, 40 never-seen test cases): RMSE 0.7 cm, CSI 0.992,
92 % of the errors within $\pm 2\sigma$, under 1 ms per map. With 41 cases it was RMSE 0.8 cm and CSI 0.991: the
emulator is already close to the limit of the PCA with 12 components (0.6 cm, CSI 0.993). Weakest for small
floods (peak below 350 m³/s), where the uncertainty is also too optimistic. Figures:
[test cases](docs/emulator_test_cases.png), [uncertainty](docs/emulator_uncertainty.png).

Parameter space (adjustable on the command line): `q_peak` 150–1200 m³/s, `width_h` 0.5–2.5 h,
`n_floodplain` 0.025–0.08. **The emulator is only valid for the trained region and within these ranges.**

Ahr valley at 20 m, 80 cases (64 training, 16 test cases; parameters `q_peak` 200–1300 m³/s, `width_h` 1–4 h,
`n_scale` 0.7–1.4): CSI 0.962, RMSE 13 cm, 97 % of the errors within $\pm 2\sigma$, about 5 ms per map
(`models/emulator_ahr_20m.joblib`). Here the regressor, not the PCA, limits the accuracy (PCA limit 5.9 cm,
CSI 0.979), so more training cases would help.

## Real region: Ahr valley (July 2021 flood)

<p>
  <img src="docs/pitch/ahr_3d.png" width="49%" alt="3D view of the valley from Dernau to Bad Neuenahr-Ahrweiler with the flood">
  <img src="docs/pitch/ahr_arrival.png" width="49%" alt="Arrival time of the water: bright = early, dark = late">
</p>

*Left: 3D view from Dernau to Bad Neuenahr-Ahrweiler (height exaggerated 2.5x). Right: arrival time of the water,
from bright (upstream, early) to dark (towards Sinzig, late). Peak 950 m³/s, 20 m cells; images made with
`docs/pitch/make_gallery.py`.*

Workflow for Altenahr to Sinzig (21 x 9 km). The input data comes from the data package
(`handover/flood_data`, see its README); everything after that is in this repository:

```bash
# data (data package, run from handover/flood_data or after pip install -e handover/flood_data)
python -m flood_data dgm1-rlp --bbox 6.96 50.497 7.26 50.575 -o data/ahr/dgm1_tiles           # 217 tiles, 352 MB
python -m flood_data glo30 --bbox 6.96 50.497 7.26 50.575 -o data/ahr/ahr_glo30_30m.tif         # defines the area
python -m flood_data mosaic data/ahr/dgm1_tiles --like data/ahr/ahr_glo30_30m.tif --dx 20 -o data/ahr/ahr_dgm1_20m.tif
python -m flood_data river --name Ahr --like data/ahr/ahr_dgm1_20m.tif -o data/ahr/ahr_river.geojson
python -m flood_data worldcover --dem data/ahr/ahr_dgm1_20m.tif -o data/ahr/ahr_worldcover_10m.tif
python -m flood_data ems --code EMSR517 --product EMSR517_AOI15_GRA_MONIT01_r1_RTP01_v3 -o data/ahr/emsr517

# simulation: one scenario file ...
flood-sim examples/scenarios/ahr_2021_950.json
# ... or a prepared region folder for several peaks, validation and the emulator
python scripts/prepare_region.py data/ahr/ahr_dgm1_20m.tif --river data/ahr/ahr_river.geojson \
    --landcover data/ahr/ahr_worldcover_10m.tif --channel-depth 1 -o data/ahr/dgm1_20m
python scripts/run_event.py data/ahr/dgm1_20m --q-peak 750 950 1150 -o results/ahr_dgm1_20m_2021
python scripts/validate_ems.py results/ahr_dgm1_20m_2021 \
    --ems data/ahr/emsr517/EMSR517_AOI15_GRA_MONIT01_r1_RTP01_v3 --region data/ahr/dgm1_20m
python scripts/generate_training_data.py --region data/ahr/dgm1_20m -n 80 --gpu -o training/ahr_dgm1_20m
python scripts/train_emulator.py training/ahr_dgm1_20m -o models/emulator_ahr_20m.joblib
```

The peak at Altenahr in 2021 is uncertain (gauge destroyed): reconstructions give about 750–1150 m³/s.

`scripts/overnight_ahr.sh` runs the training cases, the emulator, the 10 m event and its validation one after
another in the background.

**Validation against EMSR517** (20 m, roughness from WorldCover, area of 73 km², 8.4 km² observed wet):

| DEM | CSI | hit rate | false alarm ratio |
|---|---|---|---|
| Copernicus GLO-30, 30 m | 0.50–0.52 | 0.66–0.78 | 0.30–0.39 |
| DGM1 Rhineland-Palatinate, 20 m | 0.58–0.59 | 0.82–0.86 | 0.33–0.36 |
| DGM1 Rhineland-Palatinate, 10 m | 0.585–0.592 | 0.82–0.88 | 0.33–0.36 |

The ranges cover the three peaks 750, 950 and 1150 m³/s. 10 m does not improve the flood extent over 20 m (but
takes about 8x longer: 45 min instead of 6 min for three scenarios on an M1 Pro GPU).

GLO-30 is a surface model: trees and buildings count as terrain and slow the flood wave down (2–3x too slow).
Known gaps: no tributaries, no blocked bridges (they raised the water in Ahrweiler in 2021), DGM1 surveyed in
2024/25 (after the flood), narrow embankments are smoothed out at 20 m. The EMS map is based on image
interpretation and is not complete.

### Inflow from EFAS

The data package (`python -m flood_data efas`) downloads the EFAS historical simulation (v5, about 1.5 km,
6-hour means) at the inflow point and writes a CSV (`time_h,q_m3s`) for the scenario file (`"inflow": {"csv":
...}`) or `run_event.py --inflow-csv`. It needs a free account at the CEMS Early Warning Data Store. A 6-hour
mean flattens a fast flood peak. Not yet tested with real data.

## Input rasters

GeoTIFF in a **metric** coordinate system (e.g. EPSG:25832), square cells, elevations in m. NoData cells are
treated as walls. Real-world inputs (DEM, river course, land cover, inflow, observed floods) come from the data
package in `handover/flood_data`.

- `scripts/make_test_dems.py`: regenerate the synthetic test rasters
- `data/test_rasters/`: V-shaped valley, floodplain with dike/embankment/depression, basin
  ([description](data/test_rasters/README_test_rasters.json), [preview](data/test_rasters/preview.png))

## Tests

```bash
python tests/run_tests.py
```

Checks mass conservation, a flat water surface, steady flow against Manning, the isolated depression, backwater at
the embankment, GPU against CPU (with MLX installed) and the scenario files (same result as a direct run, a terrain
modification, export, rejection of invalid files). Figures go to `results/`. Run time about 4 min.

## Parameters (selection)

| Parameter | Default | Meaning |
|---|---|---|
| `n` | 0.035 | Manning roughness, number or raster |
| `alpha` | 0.5 | CFL factor (0.7 oscillates in 2D) |
| `theta` | 0.8 | de Almeida smoothing, 1 = off |
| `outlet_slope` | 0.001 | slope behind open boundaries |
| `wet_threshold` | 0.1 | from this depth [m] a cell counts as flooded |

## Data sources and attribution

- DGM1: ©GeoBasis-DE / LVermGeoRP2026, dl-de/by-2-0, www.lvermgeo.rlp.de [Daten bearbeitet]
- Copernicus DEM: produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH
  2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved
- ESA WorldCover: © ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by
  ESA WorldCover consortium (CC BY 4.0)
- River course: © OpenStreetMap contributors (ODbL)
- Flood map: Copernicus Emergency Management Service (© European Union), EMSR517
- EFAS: Copernicus Emergency Management Service, CEMS-FLOODS datasets licence

## References

- Bates, P. D., Horritt, M. S., Fewtrell, T. J. (2010): A simple inertial formulation of the shallow water
  equations for efficient two-dimensional flood inundation modelling. J. Hydrology 387, 33–45.
- de Almeida, G. A. M., Bates, P., Freer, J. E., Souvignet, M. (2012): Improving the stability of a simple
  formulation of the shallow water equations for 2-D flood modeling. Water Resour. Res. 48, W05528.
- Chow, V. T. (1959): Open-Channel Hydraulics. McGraw-Hill.
