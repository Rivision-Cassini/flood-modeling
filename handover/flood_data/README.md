# flood-data

Fetches and prepares the input data for the flood model (`flood_modeling`): terrain, river course, land cover,
inflow and observed flood extents. Everything is open data; the sources and the attribution you must show are
listed at the end.

```bash
pip install -e .            # numpy + rasterio
pip install -e ".[efas]"    # plus cdsapi for EFAS
python -m flood_data --help
```

## Tools

| Command | Module | Output |
|---|---|---|
| `glo30` | `copernicus_dem.download_glo30` | Copernicus DEM GLO-30 for a bbox, reprojected to UTM (GeoTIFF) |
| `dgm1-rlp` | `dgm1_rlp` | DGM1 Rhineland-Palatinate 1 m tiles for a bbox, checksum-verified |
| `mosaic` | `mosaic.mosaic_tiles` | tiles merged into one raster at cell size dx (average) |
| `river` | `osm.main_river` | river course from OpenStreetMap as a GeoJSON line in flow direction: the named river with the longest course through the area (or the one given with `--name`) |
| `worldcover` | `worldcover.write_for_dem` | ESA WorldCover classes, 10 m, aligned with the DEM |
| `efas` | `efas` | EFAS discharge as inflow CSV (`time_h,q_m3s`); needs an EWDS account |
| `ems` | `ems.download_vector_package` | Copernicus EMS flood map (observed flood extent) as GeoJSON |

Example, Ahr valley from Altenahr to Sinzig (July 2021 flood):

```bash
python -m flood_data glo30 --bbox 6.96 50.497 7.26 50.575 -o ahr_glo30_30m.tif
python -m flood_data dgm1-rlp --bbox 6.96 50.497 7.26 50.575 -o dgm1_tiles/      # 217 tiles, 352 MB
python -m flood_data mosaic dgm1_tiles/ --like ahr_glo30_30m.tif --dx 20 -o ahr_dgm1_20m.tif
python -m flood_data river --like ahr_dgm1_20m.tif -o ahr_river.geojson       # add --name Ahr to pick a river
python -m flood_data worldcover --dem ahr_dgm1_20m.tif -o ahr_worldcover_10m.tif
python -m flood_data ems --code EMSR517 --product EMSR517_AOI15_GRA_MONIT01_r1_RTP01_v3 -o ems/
python -m flood_data efas --lon 6.975 --lat 50.492 --start 2021-07-14T00:00 --hours 36 -o ahr_efas_2021.csv
```

`dgm1-rlp --dry-run` only lists the tiles and their total size.

## What the flood model expects

| Input | Format | Notes |
|---|---|---|
| terrain (required) | GeoTIFF, projected metric CRS (e.g. EPSG:25832), square cells, elevation in m, NoData set | a bare-earth terrain model (DTM, e.g. DGM1) gives far better results than a surface model (GLO-30 includes trees and buildings) |
| river course (required for real terrain) | GeoJSON LineString in WGS84, in flow direction | must enter the DEM area once upstream and leave it once downstream; the model burns the channel into the terrain |
| land cover (optional) | WorldCover classes, uint8 GeoTIFF, 10 m, aligned with the DEM | the model turns it into Manning roughness; without it a single roughness value is used |
| inflow | CSV `time_h,q_m3s`, or peak discharge + wave width | time 0 = start of the simulation |
| observed flood (optional) | EMS vector package folder (`observedEventA`, `areaOfInterestA`, `hydrographyA`) | only for validation |

Recommended cell size for the model: 10–30 m (finer is more accurate but much slower).

## Status

- `glo30`, `dgm1-rlp`, `mosaic`, `river`, `worldcover`, `ems`: used for the Ahr valley and tested.
- `efas`: written from the public API description of the CEMS Early Warning Data Store, not yet tested with real
  data (registration was not possible at the time). A 6-hour mean flattens a fast flood peak.

## Sources and attribution

- Copernicus DEM: produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH
  2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved
- DGM1 Rhineland-Palatinate: ©GeoBasis-DE / LVermGeoRP<year>, dl-de/by-2-0, www.lvermgeo.rlp.de [Daten bearbeitet]
  (open data, commercial use allowed with this attribution)
- ESA WorldCover: © ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by
  ESA WorldCover consortium (CC BY 4.0)
- River course: © OpenStreetMap contributors (ODbL)
- EFAS and EMS flood maps: Copernicus Emergency Management Service (© European Union)
