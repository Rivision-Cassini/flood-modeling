# Scenario file format (version 1)

A scenario file is one JSON file that contains everything the flood model needs for one run: terrain, river,
roughness, inflow, optional terrain changes, simulation settings and where to write the results.

```bash
flood-sim examples/scenarios/ahr_2021_950.json          # or: python -m flood_modeling <file>
flood-sim my_scenario.json --check                       # validate and prepare only
```

```python
from flood_modeling.scenario import Scenario, simulate
result = simulate(Scenario.from_json("examples/scenarios/ahr_2021_950.json"))
print(result.summary())
result.export()                                           # UI files into output.dir
```

## Minimal example

```json
{
  "version": 1,
  "name": "Ahr, peak 950 m3/s",
  "terrain": {"dem": "ahr_dgm1_20m.tif", "river": "ahr_river.geojson"},
  "inflow": {"hydrograph": {"q_peak_m3s": 950}},
  "output": {"dir": "results/ahr_950"}
}
```

Everything else has defaults. Relative paths are resolved against the folder of the scenario file.

## Full example

```json
{
  "version": 1,
  "name": "Ahr July 2021, peak 950 m3/s at Altenahr",
  "description": "free text",
  "terrain": {
    "dem": "../../data/ahr/ahr_dgm1_20m.tif",
    "river": "../../data/ahr/ahr_river.geojson",
    "channel_depth_m": 1.0,
    "inflow_side": "auto",
    "outlet_side": "auto",
    "outlet_slope": "auto"
  },
  "roughness": {
    "landcover": "../../data/ahr/ahr_worldcover_10m.tif",
    "table": {"50": 0.15},
    "scale": 1.0,
    "channel": 0.035
  },
  "inflow": {
    "hydrograph": {"q_peak_m3s": 950, "q_base_m3s": 20, "t_peak_h": 8, "width_h": 3}
  },
  "modifications": [
    {"type": "raise", "dz_m": 1.0, "label": "mobile flood wall",
     "polygon": [[7.0950, 50.5420], [7.0965, 50.5420], [7.0965, 50.5415], [7.0950, 50.5415]]}
  ],
  "simulation": {"duration_h": 20, "output_every_min": 15, "wet_threshold_m": 0.1, "backend": "auto"},
  "output": {"dir": "../../results/scenarios/ahr_2021_950"}
}
```

## Field reference

### Top level

| Field | Required | Description |
|---|---|---|
| `version` | no | format version, currently `1` |
| `name` | no | name shown in the summary and in `result.json` |
| `description` | no | free text |
| `terrain` | **yes** | elevation model and river, see below |
| `roughness` | no | Manning roughness, see below (default: `0.06` everywhere, `0.035` in the river) |
| `inflow` | **yes** | water entering at the upstream end of the river, see below |
| `modifications` | no | terrain changes before the run: sandbags, walls, dike breach, blocked bridge |
| `simulation` | no | duration, output interval, backend |
| `output` | no | `dir`: folder for the UI files |

### `terrain`

| Field | Default | Description |
|---|---|---|
| `dem` | – | GeoTIFF, projected metric CRS (e.g. EPSG:25832), square cells, elevation in m, NoData = wall. Recommended 10–30 m cells. A bare-earth terrain model (DGM1) is much better than a surface model (GLO-30). |
| `river` | – | **GeoJSON** LineString in WGS84, in flow direction (e.g. from OpenStreetMap), **or** a river mask (`.npy` or GeoTIFF, same grid as the DEM). The river must cross the DEM border once upstream and once downstream. |
| `channel_depth_m` | `1.0` | with a GeoJSON river: the channel is burned into the DEM with a bed that never rises downstream, lowered by this depth. A mask is used as it is (no burning). |
| `inflow_side` | `"auto"` | edge where the water enters: `N`, `S`, `W`, `E`; auto = where the river enters (mask: the higher edge) |
| `outlet_side` | `"auto"` | edge where water leaves (open boundary); all other edges are closed |
| `outlet_slope` | `"auto"` | slope behind the open edge; auto = mean slope of the river bed |

### `roughness`

Either a number (Manning n everywhere outside the river) or an object with **one** source:

| Field | Description |
|---|---|
| `value` | Manning n everywhere (default `0.06`) |
| `raster` | GeoTIFF with Manning n on the DEM grid |
| `landcover` | ESA WorldCover classes (uint8 GeoTIFF, 10 m, aligned with the DEM); turned into n with the table below and averaged per cell |

plus, for all sources:

| Field | Default | Description |
|---|---|---|
| `scale` | `1.0` | factor on n outside the river (uncertainty of the table) |
| `channel` | `0.035` | n in the river channel |
| `table` | – | only with `landcover`: overrides per class, e.g. `{"50": 0.15}` |

Default table (Chow 1959): 10 tree cover 0.10, 20 shrubland 0.07, 30 grassland 0.035, 40 cropland 0.04,
50 built-up 0.12 (stands in for the buildings missing in a terrain model), 60 bare 0.03, 80 water 0.03,
90 wetland 0.06.

### `inflow`

Exactly **one** of:

| Variant | Fields |
|---|---|
| `hydrograph` | bell-shaped wave: `q_peak_m3s` (required), `q_base_m3s` (default 10 % of the peak), `t_peak_h` (default 6), `width_h` (default 2; the flow is above half of the peak for about 1.7 × width) |
| `csv` | path to a CSV with header `time_h,q_m3s` (e.g. from EFAS); optional `scale` |
| `series` | `{"time_h": [...], "q_m3s": [...]}` inline; optional `scale` |

Time 0 is the start of the simulation; between the points the discharge is interpolated linearly, after the
last point it stays constant. The water enters in the river cells on the inflow edge.

### `modifications`

List of terrain changes, applied in order after the channel is burned:

| Field | Description |
|---|---|
| `type` | `raise` (sandbags, mobile wall), `lower` (dike breach, excavation) or `set` (fixed level, e.g. blocked bridge) |
| `dz_m` | metres to raise or lower (`raise`, `lower`) |
| `level_m` | absolute elevation in m (`set`) |
| `polygon` | ring of `[x, y]` points; closed automatically |
| `geojson` | instead of `polygon`: file with Polygon features |
| `crs` | CRS of the coordinates, default `EPSG:4326` (longitude, latitude) |
| `label` | free text, appears in `result.json` |

Example: `examples/scenarios/floodplain_blocked_culvert.json` blocks the opening in a road embankment; the
water upstream rises from 0.88 m to 2.58 m.

### `simulation`

| Field | Default | Description |
|---|---|---|
| `duration_h` | `20` | simulated time in hours |
| `output_every_min` | `15` | interval of the depth snapshots for the UI |
| `wet_threshold_m` | `0.1` | from this depth a cell counts as flooded (area, arrival time) |
| `backend` | `"auto"` | `gpu` (Apple Silicon, MLX), `cpu` (Numba/NumPy), `auto` = GPU if available |
| `alpha`, `theta` | `0.5`, `0.8` | numerical settings (CFL factor, smoothing); normally leave as they are |

### `output`

| Field | Default | Description |
|---|---|---|
| `dir` | – | folder for the UI files; `flood-sim -o <dir>` overrides it |
| `polygons.thresholds_m` | `[wet_threshold_m]` | depths for the flood extent polygons, e.g. `[0.1, 0.5]` gives two nested zones |
| `polygons.every_step` | `false` | also write the extent per time step (`flood_extent_steps.geojson`) |
| `polygons.min_area_m2` | 2 cells | smaller wet patches are left out of the polygons |

```json
"output": {"dir": "results/ahr_950", "polygons": {"thresholds_m": [0.1, 0.5], "every_step": true}}
```

## Output

`result.export()` and `flood-sim` write the UI files described in the README ("UI export format"):
`depth_tXXXXXmin.tif` per time step, `max_depth.tif`, `arrival_time_min.tif`, `result.json` and the flood extent
as polygons:

- `flood_extent.geojson`: FeatureCollection in WGS84 with one or more Polygons per threshold, enclosing every
  area where the maximum depth during the run exceeds the threshold (dry islands are holes). Properties:
  `min_depth_m` (threshold), `area_km2`, `scenario`. Use it as the closed / evacuation area on a map or as
  obstacles for routing.
- `flood_extent_steps.geojson` (with `every_step`): the same per time step, each feature with `t_min`.

In Python: `result.flood_extent([0.1, 0.5])` and `result.flood_extent_steps()` return the GeoJSON directly. In
`result.json`, `scenario` contains the scenario file itself, the summary (flooded area, maximum depth, mass
error, run time) and the derived setup (inflow and outlet edge, burned channel, roughness source, applied
modifications).

## Several scenarios

`flood-sim a.json b.json c.json` runs them one after another; on the GPU, scenarios with the same terrain,
modifications and output interval run together in one batch (different inflow and roughness are fine).

## Errors

Invalid files stop with a message naming the problem, for example
`"inflow" needs exactly one of "hydrograph", "csv", "series"` or
`river mask touches fewer than two edges: set terrain.inflow_side and outlet_side`.
