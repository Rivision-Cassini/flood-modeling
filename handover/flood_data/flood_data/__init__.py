"""flood-data: fetch and prepare the input data for the flood model (flood_modeling).

Modules:
  copernicus_dem  Copernicus DEM GLO-30 for an area (surface model, Europe-wide)
  dgm1_rlp        DGM1 Rhineland-Palatinate tiles (1 m terrain model, open data)
  mosaic          merge DEM tiles into one raster at a target cell size
  osm             river course from OpenStreetMap as a line in flow direction (GeoJSON)
  worldcover      ESA WorldCover land cover on the DEM grid (for Manning roughness)
  efas            discharge time series from EFAS (inflow)
  ems             observed flood extents from Copernicus EMS (validation)

Command line: python -m flood_data --help
"""
__version__ = "0.1.0"
