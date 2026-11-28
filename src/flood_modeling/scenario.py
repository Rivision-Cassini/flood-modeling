"""Scenario files: everything the flood model needs for one run, in one JSON file.

    from flood_modeling.scenario import Scenario, simulate
    result = simulate(Scenario.from_json("examples/scenarios/ahr_2021_950.json"))
    result.summary()            # flooded area, max depth, mass error, ...
    result.export()             # files for the UI (see raster_io.export_for_ui)

Format reference with all fields and defaults: docs/scenario_format.md
"""
from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FORMAT_VERSION = 1
SIMULATION_DEFAULTS = dict(duration_h=20.0, output_every_min=15.0, wet_threshold_m=0.1, backend="auto",
                           alpha=0.5, theta=0.8)
TERRAIN_DEFAULTS = dict(channel_depth_m=1.0, inflow_side="auto", outlet_side="auto", outlet_slope="auto")
ROUGHNESS_DEFAULTS = dict(value=0.06, scale=1.0, channel=0.035)
HYDROGRAPH_DEFAULTS = dict(t_peak_h=6.0, width_h=2.0)
POLYGON_DEFAULTS = dict(thresholds_m=None, every_step=False, min_area_m2=None)   # None: [wet_threshold_m], 2 cells
_TOP_KEYS = {"version", "name", "terrain", "roughness", "inflow", "modifications", "simulation", "output",
             "description"}


# ---------------------------------------------------------------------------------------------- scenario
@dataclass
class Scenario:
    """One flood scenario. Paths may be relative to base_dir (the folder of the JSON file)."""
    terrain: dict
    inflow: dict
    roughness: float | dict = 0.06
    simulation: dict = field(default_factory=dict)
    modifications: list = field(default_factory=list)
    output: dict = field(default_factory=dict)
    name: str = "scenario"
    description: str = ""
    base_dir: Path = field(default=Path("."), repr=False, compare=False)

    @classmethod
    def from_dict(cls, d, base_dir="."):
        validate(d)
        return cls(terrain=dict(d["terrain"]), inflow=dict(d["inflow"]), roughness=copy.deepcopy(d.get("roughness", 0.06)),
                   simulation=dict(d.get("simulation", {})), modifications=list(d.get("modifications", [])),
                   output=dict(d.get("output", {})), name=d.get("name", "scenario"),
                   description=d.get("description", ""), base_dir=Path(base_dir))

    @classmethod
    def from_json(cls, path):
        path = Path(path)
        return cls.from_dict(json.loads(path.read_text()), base_dir=path.parent)

    def to_dict(self):
        d = dict(version=FORMAT_VERSION, name=self.name, terrain=self.terrain, roughness=self.roughness,
                 inflow=self.inflow, simulation=self.simulation, modifications=self.modifications,
                 output=self.output)
        if self.description:
            d["description"] = self.description
        return copy.deepcopy(d)

    def to_json(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False))
        return path

    def path(self, p):
        """Resolve a path from the file: absolute, or relative to the scenario file's folder."""
        p = Path(p)
        return p if p.is_absolute() else (self.base_dir / p)

    def sim(self, key):
        return self.simulation.get(key, SIMULATION_DEFAULTS[key])


def validate(d):
    """Check a scenario dict and raise ValueError with a readable message."""
    if not isinstance(d, dict):
        raise ValueError("scenario must be a JSON object")
    unknown = set(d) - _TOP_KEYS
    if unknown:
        raise ValueError(f"unknown top-level keys: {sorted(unknown)} (allowed: {sorted(_TOP_KEYS)})")
    if d.get("version", FORMAT_VERSION) != FORMAT_VERSION:
        raise ValueError(f"unsupported format version {d.get('version')} (this program reads {FORMAT_VERSION})")
    t = d.get("terrain")
    if not isinstance(t, dict) or "dem" not in t:
        raise ValueError('"terrain" with "dem" (GeoTIFF path) is required')
    if "river" not in t:
        raise ValueError('"terrain.river" is required (GeoJSON line in flow direction, or a .npy/.tif river mask)')
    inf = d.get("inflow")
    kinds = [k for k in ("hydrograph", "csv", "series") if isinstance(inf, dict) and k in inf]
    if len(kinds) != 1:
        raise ValueError('"inflow" needs exactly one of "hydrograph", "csv", "series"')
    if kinds[0] == "hydrograph" and "q_peak_m3s" not in inf["hydrograph"]:
        raise ValueError('"inflow.hydrograph.q_peak_m3s" is required')
    if kinds[0] == "series" and not {"time_h", "q_m3s"} <= set(inf["series"]):
        raise ValueError('"inflow.series" needs "time_h" and "q_m3s" lists')
    r = d.get("roughness", 0.06)
    if isinstance(r, dict):
        if len([k for k in ("value", "raster", "landcover") if k in r]) > 1:
            raise ValueError('"roughness" takes only one of "value", "raster", "landcover"')
    elif not isinstance(r, (int, float)):
        raise ValueError('"roughness" must be a number or an object')
    for i, m in enumerate(d.get("modifications", [])):
        if m.get("type") not in ("raise", "lower", "set"):
            raise ValueError(f'modifications[{i}].type must be "raise", "lower" or "set"')
        if not ("polygon" in m or "geojson" in m):
            raise ValueError(f'modifications[{i}] needs "polygon" (list of [lon, lat]) or "geojson" (file)')
        if m["type"] in ("raise", "lower") and "dz_m" not in m:
            raise ValueError(f'modifications[{i}] of type {m["type"]} needs "dz_m"')
        if m["type"] == "set" and "level_m" not in m:
            raise ValueError(f'modifications[{i}] of type "set" needs "level_m"')
    unknown_sim = set(d.get("simulation", {})) - set(SIMULATION_DEFAULTS)
    if unknown_sim:
        raise ValueError(f"unknown simulation keys: {sorted(unknown_sim)}")
    out = d.get("output", {})
    if set(out) - {"dir", "polygons"}:
        raise ValueError(f"unknown output keys: {sorted(set(out) - {'dir', 'polygons'})}")
    if set(out.get("polygons", {})) - set(POLYGON_DEFAULTS):
        raise ValueError(f"unknown output.polygons keys: {sorted(set(out['polygons']) - set(POLYGON_DEFAULTS))}")
    return True


# ---------------------------------------------------------------------------------------------- terrain
@dataclass
class Prepared:
    z: np.ndarray
    profile: dict
    river: np.ndarray
    inflow_cells: np.ndarray
    boundary: dict
    outlet_slope: float
    n: np.ndarray
    info: dict


def _read_line(path):
    """GeoJSON (FeatureCollection / Feature / LineString / MultiLineString) -> one (lon, lat) line."""
    from .terrain import chain_lines
    g = json.loads(Path(path).read_text())
    geoms = [f["geometry"] for f in g["features"]] if g.get("type") == "FeatureCollection" else \
        [g["geometry"]] if g.get("type") == "Feature" else [g]
    parts = []
    for gm in geoms:
        if gm["type"] == "LineString":
            parts.append(np.asarray(gm["coordinates"], float)[:, :2])
        elif gm["type"] == "MultiLineString":
            parts += [np.asarray(c, float)[:, :2] for c in gm["coordinates"]]
    if not parts:
        raise ValueError(f"no LineString in {path}")
    return parts[0] if len(parts) == 1 else chain_lines(parts)


def _read_mask(path, shape):
    p = str(path)
    if p.endswith(".npy"):
        m = np.load(p).astype(bool)
    else:
        import rasterio
        with rasterio.open(p) as s:
            m = s.read(1) > 0
    if m.shape != shape:
        raise ValueError(f"river mask {m.shape} does not match the DEM {shape}")
    return m


def _edge(mask, side):
    from .model.common import edge_cells
    return edge_cells(mask, side)


def _modify(z, prof, mods, sc):
    import rasterio.features
    from rasterio.warp import transform_geom
    applied = []
    for m in mods:
        if "geojson" in m:
            g = json.loads(sc.path(m["geojson"]).read_text())
            geoms = [f["geometry"] for f in g.get("features", [g])] if g.get("type") != "Polygon" else [g]
        else:
            ring = [list(map(float, c)) for c in m["polygon"]]
            if ring[0] != ring[-1]:
                ring.append(ring[0])
            geoms = [dict(type="Polygon", coordinates=[ring])]
        src_crs = m.get("crs", "EPSG:4326")
        geoms = [transform_geom(src_crs, prof["crs"], g) for g in geoms]
        mask = rasterio.features.rasterize(geoms, out_shape=z.shape, transform=prof["transform"]).astype(bool)
        if m["type"] == "raise":
            z[mask] += float(m["dz_m"])
        elif m["type"] == "lower":
            z[mask] -= float(m["dz_m"])
        else:
            z[mask] = float(m["level_m"])
        applied.append(dict(type=m["type"], label=m.get("label", ""), cells=int(mask.sum())))
    return applied


def prepare(sc: Scenario) -> Prepared:
    """Load terrain, burn the river channel, apply modifications, build the roughness and inflow cells."""
    from .model.raster_io import load_dem
    from .terrain import boundary_side, burn_river, river_path

    t = {**TERRAIN_DEFAULTS, **sc.terrain}
    z, prof = load_dem(sc.path(t["dem"]))
    prof["shape"] = z.shape
    dx = prof["dx"]
    river_file = str(t["river"])
    info = dict(dem=str(t["dem"]), river=river_file)
    if river_file.lower().endswith((".geojson", ".json")):
        line = _read_line(sc.path(river_file))
        path = river_path(line, prof["transform"], prof["crs"], z.shape)
        z, river, bed = burn_river(z, path, channel_depth=float(t["channel_depth_m"]))
        side_in, side_out = boundary_side(path[0], z.shape), boundary_side(path[-1], z.shape)
        slope = (bed[0] - bed[-1]) / max(len(path) * dx, dx)
        info.update(river_cells=len(path), channel_burned_m=float(t["channel_depth_m"]))
    else:                                              # mask: terrain is used as it is
        river = _read_mask(sc.path(river_file), z.shape)
        edges = {s: _edge(river, s) for s in "NSWE"}
        zmean = {s: float(np.nanmean(z[e])) for s, e in edges.items() if e.any()}
        if len(zmean) < 2 and (t["inflow_side"] == "auto" or t["outlet_side"] == "auto"):
            raise ValueError("river mask touches fewer than two edges: set terrain.inflow_side and outlet_side")
        side_in = max(zmean, key=zmean.get) if zmean else None
        side_out = min(zmean, key=zmean.get) if zmean else None
        slope = None
        if side_in and side_out and side_in != side_out:
            ri, ci = np.argwhere(edges[side_in]).mean(axis=0)
            ro, co = np.argwhere(edges[side_out]).mean(axis=0)
            slope = (zmean[side_in] - zmean[side_out]) / max(np.hypot(ri - ro, ci - co) * dx * 1.3, dx)
        info.update(river_cells=int(river.sum()), channel_burned_m=0.0)
    side_in = side_in if t["inflow_side"] == "auto" else t["inflow_side"]
    side_out = side_out if t["outlet_side"] == "auto" else t["outlet_side"]
    if side_in is None or side_out is None:
        raise ValueError("could not determine inflow/outlet edge: the river must cross the DEM border")
    slope = float(t["outlet_slope"]) if t["outlet_slope"] != "auto" else max(slope or 0.001, 1e-4)
    info["modifications"] = _modify(z, prof, sc.modifications, sc)
    boundary = {s: "closed" for s in "NSWE"}
    boundary[side_out] = "open"
    inflow_cells = _edge(river, side_in)
    if not inflow_cells.any():
        raise ValueError(f"no river cells on the inflow edge {side_in}")

    r = sc.roughness if isinstance(sc.roughness, dict) else dict(value=float(sc.roughness))
    r = {**ROUGHNESS_DEFAULTS, **r}
    if "raster" in r:
        n, _ = load_dem(sc.path(r["raster"]))
        n = np.nan_to_num(n, nan=float(r["value"]))
        rsrc = f"raster {r['raster']}"
    elif "landcover" in r:
        from .roughness import manning_from_landcover_file
        table = {int(k): float(v) for k, v in r.get("table", {}).items()} or None
        if table:
            from .roughness import MANNING_WORLDCOVER
            table = {**MANNING_WORLDCOVER, **table}
        n = manning_from_landcover_file(sc.path(r["landcover"]), prof, table=table)
        rsrc = f"land cover {r['landcover']}"
    else:
        n = np.full(z.shape, float(r["value"]))
        rsrc = f"uniform {r['value']}"
    n = np.where(river, float(r["channel"]), n * float(r["scale"]))
    info.update(inflow_side=side_in, outlet_side=side_out, outlet_slope=round(slope, 5), roughness=rsrc,
                roughness_scale=float(r["scale"]))
    return Prepared(z, prof, river, inflow_cells, boundary, slope, n, info)


def _inflow(sc: Scenario):
    """-> (inflow for the GPU: tuple, Q(t) for the CPU, peak m³/s, longest time in s or None)."""
    from .model.common import hydrograph
    inf = sc.inflow
    if "hydrograph" in inf:
        h = {**HYDROGRAPH_DEFAULTS, **inf["hydrograph"]}
        qp = float(h["q_peak_m3s"])
        qb = float(h.get("q_base_m3s", 0.1 * qp))
        par = (qb, qp, float(h["t_peak_h"]), float(h["width_h"]))
        return par, hydrograph(*par), qp, None
    if "csv" in inf:
        tab = np.genfromtxt(sc.path(inf["csv"]), delimiter=",", names=True)
        th, q = np.asarray(tab["time_h"], float), np.asarray(tab["q_m3s"], float)
    else:
        th, q = np.asarray(inf["series"]["time_h"], float), np.asarray(inf["series"]["q_m3s"], float)
    q = q * float(inf.get("scale", 1.0))
    ts = th * 3600
    return (ts, q), (lambda t: float(np.interp(t, ts, q))), float(q.max()), float(ts.max())


# ---------------------------------------------------------------------------------------------- result
@dataclass
class Result:
    scenario: Scenario
    profile: dict
    snapshots: list                 # [(t_s, depth array)] every output_every_min
    max_depth: np.ndarray
    arrival_time_s: np.ndarray      # NaN where the cell never got wet
    river: np.ndarray
    mass_error: float
    runtime_s: float
    backend: str
    info: dict
    _sim: object = field(default=None, repr=False)

    @property
    def wet_threshold(self):
        return self.scenario.sim("wet_threshold_m")

    @property
    def flooded_km2(self):
        return float((self.max_depth > self.wet_threshold).sum() * self.profile["dx"] ** 2 / 1e6)

    def summary(self):
        return dict(name=self.scenario.name, flooded_km2=round(self.flooded_km2, 3),
                    max_depth_m=round(float(np.nanmax(self.max_depth)), 2), peak_inflow_m3s=self.info["peak_inflow_m3s"],
                    duration_h=self.scenario.sim("duration_h"), mass_error=float(f"{self.mass_error:.1e}"),
                    runtime_s=round(self.runtime_s, 1), backend=self.backend)

    def _polygon_settings(self):
        pol = {**POLYGON_DEFAULTS, **self.scenario.output.get("polygons", {})}
        pol["thresholds_m"] = [float(t) for t in (pol["thresholds_m"] or [self.wet_threshold])]
        return pol

    def flood_extent(self, thresholds=None, min_area_m2=None):
        """Flood extent (maximum over the run) as GeoJSON FeatureCollection in WGS84, one zone per threshold."""
        from .extent import extent_geojson
        pol = self._polygon_settings()
        return extent_geojson(self.max_depth, self.profile["transform"], self.profile["crs"],
                              thresholds=thresholds or pol["thresholds_m"],
                              min_area_m2=min_area_m2 if min_area_m2 is not None else pol["min_area_m2"],
                              properties=dict(scenario=self.scenario.name))

    def flood_extent_steps(self, threshold=None):
        """Flood extent per time step (features carry t_min) as GeoJSON FeatureCollection in WGS84."""
        from .extent import extent_steps_geojson
        pol = self._polygon_settings()
        return extent_steps_geojson(self.snapshots, self.profile["transform"], self.profile["crs"],
                                    threshold=threshold or pol["thresholds_m"][0], min_area_m2=pol["min_area_m2"])

    def export(self, outdir=None):
        """Write the UI files (depth per time step, max depth, arrival time, result.json) and the flood extent
        polygons (flood_extent.geojson, optionally flood_extent_steps.geojson). Default folder: output.dir."""
        from .extent import write_geojson
        from .model.raster_io import export_for_ui
        if outdir is None:                              # from the file: relative to the scenario file
            if not self.scenario.output.get("dir"):
                raise ValueError('no output folder: pass one or set "output": {"dir": ...} in the scenario')
            outdir = self.scenario.path(self.scenario.output["dir"])
        pol = self._polygon_settings()
        extent = dict(file="flood_extent.geojson", thresholds_m=pol["thresholds_m"])
        if pol["every_step"]:
            extent["steps_file"] = "flood_extent_steps.geojson"
        meta = dict(name=self.scenario.name, summary=self.summary(), setup=self.info, extent=extent,
                    scenario=self.scenario.to_dict())
        out = export_for_ui(outdir, self.profile, self.snapshots, self._sim, scenario=meta)
        write_geojson(self.flood_extent(), Path(outdir) / extent["file"])
        if pol["every_step"]:
            write_geojson(self.flood_extent_steps(), Path(outdir) / extent["steps_file"])
        return out


# ---------------------------------------------------------------------------------------------- run
def _backend(name):
    from .model.local_inertial_gpu import HAVE_MLX
    if name == "gpu" and not HAVE_MLX:
        raise RuntimeError("backend gpu needs MLX (Apple Silicon): pip install mlx")
    return "gpu" if (name == "gpu" or (name == "auto" and HAVE_MLX)) else "cpu"


def simulate(scenarios, verbose=False, progress=None):
    """Run one Scenario (returns a Result) or a list (returns a list). On the GPU, scenarios with the same
    terrain, modifications and output interval run together in one batch.
    progress: optional callback progress(fraction) with fraction 0..1 of the simulated time (GPU: per output
    step; CPU: at the start and end of each scenario)."""
    single = isinstance(scenarios, Scenario)
    scs = [scenarios] if single else list(scenarios)
    prepared = [prepare(sc) for sc in scs]
    results = [None] * len(scs)
    groups = {}
    for i, (sc, pr) in enumerate(zip(scs, prepared)):
        key = (_backend(sc.sim("backend")), str(sc.path(sc.terrain["dem"]).resolve()), str(sc.terrain["river"]),
               json.dumps(sc.terrain, sort_keys=True), json.dumps(sc.modifications, sort_keys=True),
               pr.info["inflow_side"], pr.info["outlet_side"], round(pr.outlet_slope, 6),
               sc.sim("output_every_min"), sc.sim("wet_threshold_m"), sc.sim("alpha"), sc.sim("theta"))
        groups.setdefault(key, []).append(i)
    for key, idx in groups.items():
        backend = key[0]
        t0 = time.time()
        if backend == "gpu":
            _run_gpu([scs[i] for i in idx], [prepared[i] for i in idx], results, idx, t0, progress)
        else:
            for k, i in enumerate(idx):
                if progress:
                    progress(k / len(idx))
                _run_cpu(scs[i], prepared[i], results, i)
        if verbose:
            for i in idx:
                print(f"  {scs[i].name}: {results[i].summary()}")
    if progress:
        progress(1.0)
    return results[0] if single else results


def _run_cpu(sc, pr, results, i):
    from .model.local_inertial import Inflow, LocalInertial
    t0 = time.time()
    _, qfun, qpeak, _ = _inflow(sc)
    sim = LocalInertial(pr.z, pr.profile["dx"], n=pr.n, boundary=pr.boundary, outlet_slope=pr.outlet_slope,
                        inflows=[Inflow(pr.inflow_cells, qfun)], alpha=sc.sim("alpha"), theta=sc.sim("theta"),
                        wet_threshold=sc.sim("wet_threshold_m"))
    snaps = sim.run(sc.sim("duration_h") * 3600, out_every=sc.sim("output_every_min") * 60, verbose=False)
    results[i] = Result(sc, pr.profile, snaps, sim.h_max.copy(), sim.t_arrival.copy(), pr.river, sim.mass_error(),
                        time.time() - t0, "cpu (numba)" if sim.fast else "cpu (numpy)",
                        dict(pr.info, peak_inflow_m3s=qpeak), _sim=sim)


def _run_gpu(scs, prs, results, idx, t0, progress=None):
    from .model.local_inertial_gpu import LocalInertialGPU
    pr0, sc0 = prs[0], scs[0]
    infl = [_inflow(sc) for sc in scs]
    table_h = max([(x[3] or 0) / 3600 for x in infl] + [sc.sim("duration_h") for sc in scs]) \
        if any(x[3] for x in infl) else 0.0
    sim = LocalInertialGPU(pr0.z, pr0.profile["dx"], batch=len(scs), boundary=pr0.boundary,
                           outlet_slope=pr0.outlet_slope, inflow_masks=[pr0.inflow_cells],
                           out_every=sc0.sim("output_every_min") * 60, wet_threshold=sc0.sim("wet_threshold_m"),
                           alpha=sc0.sim("alpha"), theta=sc0.sim("theta"), table_hours=table_h)
    snaps = {}
    for s, (sc, pr, x) in enumerate(zip(scs, prs, infl)):
        sim.set_case(s, n=pr.n, inflows=[x[0]], t_end=sc.sim("duration_h") * 3600)
        snaps[s] = [(0.0, np.zeros(pr.z.shape))]
    t_total = sum(sc.sim("duration_h") * 3600 for sc in scs)
    done = [0.0] * len(scs)
    for s, t, final in sim.run():
        snaps[s].append((t, np.array(sim.h[s])))
        if progress:
            done[s] = t
            progress(min(0.999, sum(done) / t_total))
    dt_run = time.time() - t0
    for s, (i, sc, pr, x) in enumerate(zip(idx, scs, prs, infl)):
        res = sim.case(s)
        results[i] = Result(sc, pr.profile, snaps[s], res.h_max, res.t_arrival, pr.river, res.mass_error(),
                            dt_run, "gpu (mlx)", dict(pr.info, peak_inflow_m3s=x[2]), _sim=res)
