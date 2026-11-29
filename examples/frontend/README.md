# Frontend example: one request, one result

Real example from the backend (`flood-backend`), Ahr valley, peak 950 m³/s.

| File | Direction | Content |
|---|---|---|
| `simulation_request.json` | frontend → backend | body of `POST /api/simulations`: region + scenario parameters (no file paths) |
| `flood_extent.geojson` | backend → frontend | flooded area as polygons (WGS84), from `extent_url` of the finished job |
| `flooded_roads.geojson` | backend → frontend | flooded and cut-off roads of the Ahr bbox run (950 m³/s), from `roads_url` |
| `simulation_request_bbox.json` | frontend → backend | the same for any rectangle drawn on the map: `bbox` instead of `region` |

## Any rectangle on the map (bbox)

`"bbox": [west, south, east, north]` in degrees, longitude first (Leaflet's `getBounds()` gives
`[[south, west], [north, east]]`, so reorder). The server fetches terrain, river and land cover for the rectangle,
then simulates. Differences to a region:

- `inflow` is required: the discharge where the river enters the rectangle.
- optional `"river": {"name": "Ahr"}`; default: the longest river crossing the rectangle.
- the job first has `status: "acquiring"` (data download, `stage` says which), then `running`; `progress` (0..1)
  is there for a progress bar.
- `region_url` of the job: GeoJSON with the rectangle and the river course used, to show which river was simulated.
- at most 30 km per side; no emulator (every change is a new simulation of a few minutes).

## Flow

1. `POST /api/simulations` with `simulation_request.json` → `{"id": "...", "status": "queued", "url": "/api/simulations/<id>"}`
2. poll `GET /api/simulations/<id>` every few seconds until `status` is `done` (here about 2 min on the GPU)
   or `failed` (then `error` says why)
3. `GET <extent_url>` → `flood_extent.geojson`; in Leaflet: `L.geoJSON(data).addTo(map)`

The finished job also returns `summary` (flooded area, max depth), `bounds` ([[south, west], [north, east]]) and
`frames` (one transparent PNG per 15 min for a time slider, `L.imageOverlay(frame.url, bounds)`).

## Request fields

- `region`: region on the server (`GET /api/regions` lists them with defaults and map bounds)
- `inflow.hydrograph`: peak discharge `q_peak_m3s`, base flow `q_base_m3s`, time of the peak `t_peak_h`, wave width
  `width_h`; or `inflow.series` with `time_h` and `q_m3s` lists
- `roughness.scale`: factor on the region's roughness (1 = as prepared)
- `modifications`: terrain changes in polygons (`raise` / `lower` by `dz_m`, `set` to `level_m`), e.g. sandbags
- `simulation`: `duration_h`, `output_every_min`
- `polygons`: depth thresholds for the result polygons (`thresholds_m`), `every_step` for polygons per time step

## Result polygons

FeatureCollection, one or more `Polygon` features per threshold (dry islands are holes). Feature properties:
`min_depth_m` (0.1 = flooded, 0.5 = deeper than 0.5 m), `area_km2`, `scenario`. Collection properties: the
thresholds and the total area per threshold (`area_km2_over_0.1m`: 11.04 km² here). Draw the deeper zones on top
(they come last).

For instant results while moving a slider, use the emulator instead:
`GET /api/emulator/ahr/extent.geojson?q_peak=950&width_h=3&n_scale=1&thresholds=0.1,0.5` (milliseconds).

## Flooded roads

Every finished simulation also has the flooded roads (OpenStreetMap roads cut to the parts in water) as GeoJSON
lines: `roads_url` in the job / in the answer of `POST /api/simulation`, or `GET /api/roads` for the latest one.
Properties per piece: `kind` (`impassable` ≥ 0.3 m, `wet`, or `cut_off` = dry but every way out is flooded),
`name`, `ref` (e.g. "B 267"), `highway`, `length_m`, `max_depth_m`, `impassable`, `flooded_from_min`,
`impassable_from_min`. Collection properties include `cut_off_areas` (e.g. villages without access).
Colour by kind on top of the flood:
`L.geoJSON(roads, {style: f => ({color: {impassable: "#e11d48", wet: "#fb923c", cut_off: "#7c3aed"}[f.properties.kind], weight: 3})}).addTo(map)`.

