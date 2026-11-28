"""Command line for flood-data. Examples (Ahr valley, Altenahr to Sinzig):

  python -m flood_data glo30 --bbox 6.96 50.497 7.26 50.575 -o ahr_glo30_30m.tif
  python -m flood_data dgm1-rlp --bbox 6.96 50.497 7.26 50.575 -o dgm1_tiles/
  python -m flood_data mosaic dgm1_tiles/ --like ahr_glo30_30m.tif --dx 20 -o ahr_dgm1_20m.tif
  python -m flood_data river --like ahr_dgm1_20m.tif -o ahr_river.geojson      # --name Ahr to pick one
  python -m flood_data worldcover --dem ahr_dgm1_20m.tif -o ahr_worldcover_10m.tif
  python -m flood_data efas --lon 6.975 --lat 50.492 --start 2021-07-14T00:00 --hours 36 -o ahr_efas_2021.csv
  python -m flood_data ems --code EMSR517 --product EMSR517_AOI15_GRA_MONIT01_r1_RTP01_v3 -o ems/
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path


def _bbox_of(path):
    import rasterio
    from rasterio.warp import transform_bounds
    with rasterio.open(path) as s:
        return transform_bounds(s.crs, "EPSG:4326", *s.bounds)


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m flood_data", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("glo30", help="Copernicus DEM GLO-30 for a bbox")
    g.add_argument("--bbox", nargs=4, type=float, required=True, metavar=("W", "S", "E", "N"))
    g.add_argument("--dx", type=float, default=30.0)
    g.add_argument("--epsg", type=int, default=None)
    g.add_argument("-o", "--out", required=True)

    d = sub.add_parser("dgm1-rlp", help="download DGM1 Rhineland-Palatinate tiles for a bbox")
    d.add_argument("--bbox", nargs=4, type=float, required=True, metavar=("W", "S", "E", "N"))
    d.add_argument("--index", default=None, help="Metalink index (URL or file); default: whole state")
    d.add_argument("--dry-run", action="store_true", help="only list tiles and total size")
    d.add_argument("-o", "--out", required=True, help="folder for the tiles")

    m = sub.add_parser("mosaic", help="merge tiles into one raster at cell size dx")
    m.add_argument("tiles")
    m.add_argument("--like", help="area + CRS from this raster")
    m.add_argument("--bounds", nargs=4, type=float, metavar=("LEFT", "BOTTOM", "RIGHT", "TOP"))
    m.add_argument("--dx", type=float, required=True)
    m.add_argument("--source", default=None)
    m.add_argument("-o", "--out", required=True)

    r = sub.add_parser("river", help="river course from OpenStreetMap as GeoJSON line (flow direction)")
    r.add_argument("--name", help="river name in OSM, e.g. Ahr; default: the longest river crossing the area")
    r.add_argument("--bbox", nargs=4, type=float, metavar=("W", "S", "E", "N"))
    r.add_argument("--like", help="take the bbox from this raster")
    r.add_argument("-o", "--out", required=True)

    w = sub.add_parser("worldcover", help="ESA WorldCover classes (10 m) aligned with a DEM")
    w.add_argument("--dem", required=True)
    w.add_argument("-o", "--out", required=True)

    e = sub.add_parser("efas", help="EFAS discharge time series as inflow CSV (needs an EWDS account)")
    e.add_argument("--lon", type=float, required=True)
    e.add_argument("--lat", type=float, required=True)
    e.add_argument("--start", default="2021-07-14T00:00", help="start (UTC), becomes t = 0")
    e.add_argument("--hours", type=float, default=36.0)
    e.add_argument("--radius-km", type=float, default=3.0)
    e.add_argument("--nc", help="existing EFAS discharge NetCDF instead of downloading")
    e.add_argument("--upstream-nc", help="existing EFAS upstream-area NetCDF")
    e.add_argument("-o", "--out", required=True)

    s = sub.add_parser("ems", help="Copernicus EMS vector package (observed flood extent)")
    s.add_argument("--code", required=True, help="activation, e.g. EMSR517")
    s.add_argument("--product", required=True, help="e.g. EMSR517_AOI15_GRA_MONIT01_r1_RTP01_v3")
    s.add_argument("-o", "--out", required=True)

    a = p.parse_args(argv)

    if a.cmd == "glo30":
        from .copernicus_dem import download_glo30
        print(download_glo30(a.bbox, a.out, dx=a.dx, epsg=a.epsg))
    elif a.cmd == "dgm1-rlp":
        from . import dgm1_rlp
        Path(a.out).mkdir(parents=True, exist_ok=True)
        if a.index:
            tiles = dgm1_rlp.read_index(a.index)
        else:                                   # state-wide index, kept next to the tiles for reuse
            tiles = dgm1_rlp.read_index(dgm1_rlp.STATE_INDEX, cache=Path(a.out) / "index.meta4")
        sel = dgm1_rlp.tiles_for_bounds(tiles, dgm1_rlp.bounds_from_wgs84(a.bbox))
        years = sorted({t["year"] for t in sel})
        print(f"{len(sel)} tiles, {sum(t['size'] for t in sel) / 1e6:.0f} MB, survey years {years}")
        if not a.dry_run:
            dgm1_rlp.download_tiles(sel, a.out)
            print("attribution:", dgm1_rlp.ATTRIBUTION.format(year=dt.date.today().year))
    elif a.cmd == "mosaic":
        from .mosaic import mosaic_tiles
        path, used, nodata = mosaic_tiles(a.tiles, a.out, a.dx, bounds=a.bounds, like=a.like, source=a.source)
        print(f"{used} tiles -> {path} (NoData {nodata * 100:.2f} %)")
    elif a.cmd == "river":
        from . import osm
        bbox = a.bbox or (_bbox_of(a.like) if a.like else None)
        if bbox is None:
            sys.exit("give --bbox or --like")
        name, line, inside = osm.main_river(bbox, name=a.name)
        osm.write_geojson(line, a.out, name=name)
        print(f"{name}: {len(line)} points, {inside / 1000:.1f} km inside the area -> {a.out} ({osm.ATTRIBUTION})")
    elif a.cmd == "worldcover":
        from .worldcover import write_for_dem
        shares = write_for_dem(a.dem, a.out)
        print(a.out, json.dumps(shares, ensure_ascii=False))
    elif a.cmd == "efas":
        from . import efas
        start = dt.datetime.fromisoformat(a.start)
        out = Path(a.out)
        nc = a.nc or str(out.with_suffix("")) + "_dis06.nc"
        up = a.upstream_nc or (None if a.nc else str(out.with_suffix("")) + "_uparea.nc")
        if not a.nc and not efas.download(a.lon, a.lat, start, a.hours, nc, up):
            up = None
        th, q, info = efas.inflow_series(nc, a.lon, a.lat, start, a.hours, upstream_nc=up, radius_km=a.radius_km)
        efas.write_csv(th, q, out)
        k = int(q.argmax())
        print(f"EFAS cell {info['cell_lon']:.4f}, {info['cell_lat']:.4f} ({info['selected_by']}, "
              f"{info['distance_km']:.1f} km away); peak {q[k]:.0f} m³/s at t = {th[k]:.1f} h -> {out}")
    elif a.cmd == "ems":
        from . import ems
        folder = ems.download_vector_package(a.code, a.product, a.out)
        print(folder, json.dumps(ems.layers(folder)))


if __name__ == "__main__":
    main()
