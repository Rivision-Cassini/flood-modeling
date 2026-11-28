"""flood-modeling: 2D flood simulation on elevation rasters (CASSINI Hackathon).

Simplest use: a scenario file (JSON) in, flood maps out.

    from flood_modeling import Scenario, simulate
    result = simulate(Scenario.from_json("scenario.json"))
    result.summary(); result.export()

Format of the scenario file: docs/scenario_format.md. Command line: flood-sim scenario.json
"""
from .model import (G, HAVE_MLX, HAVE_NUMBA, NODATA, Inflow, LocalInertial, LocalInertialGPU, bathtub,
                    constant, edge_cells, export_for_ui, hydrograph, load_dem, modify_terrain, save_raster,
                    simulate_gpu)
from .scenario import Result, Scenario, simulate

__version__ = "0.5.0"
__all__ = ["Scenario", "simulate", "Result",
           "LocalInertial", "Inflow", "bathtub", "load_dem", "save_raster", "export_for_ui",
           "hydrograph", "constant", "edge_cells", "modify_terrain", "HAVE_NUMBA", "G", "NODATA",
           "LocalInertialGPU", "simulate_gpu", "HAVE_MLX"]
