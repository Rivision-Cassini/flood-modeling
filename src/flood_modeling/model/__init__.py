"""The flood models, one file per model.

  bathtub.py           1) bathtub(...)      Bathtub model with connectivity (fast, final state only)
  local_inertial.py    2) LocalInertial     Time-dependent 2D model after Bates et al. (2010), like LISFLOOD-FP
  _numba_kernel.py        Fast time-step kernel for LocalInertial (optional, Numba)
  local_inertial_gpu.py   LocalInertialGPU: the same model on the Mac GPU (MLX), many cases at once
  common.py               Constants, inflow curves, boundary/terrain tools
  raster_io.py            GeoTIFF read/write, export for the UI

Conventions
  - Raster: z[i, j], i = row (southward), j = column (eastward), cell size dx [m]
  - h      water depth at cell centres [m]
  - qx     discharge per unit width on vertical edges, shape (ny, nx+1), + = eastward  [m²/s]
  - qy     discharge per unit width on horizontal edges, shape (ny+1, nx), + = southward [m²/s]
  - NoData cells are walls (no flow).
"""
from ._numba_kernel import HAVE_NUMBA
from .bathtub import bathtub
from .common import G, NODATA, constant, edge_cells, hydrograph, modify_terrain
from .local_inertial import Inflow, LocalInertial
from .local_inertial_gpu import HAVE_MLX, LocalInertialGPU, simulate_gpu
from .raster_io import export_for_ui, load_dem, save_raster

__all__ = ["LocalInertial", "Inflow", "bathtub", "load_dem", "save_raster", "export_for_ui",
           "hydrograph", "constant", "edge_cells", "modify_terrain", "HAVE_NUMBA", "G", "NODATA",
           "LocalInertialGPU", "simulate_gpu", "HAVE_MLX"]
