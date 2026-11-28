"""Observed flood extents from Copernicus Emergency Management Service (EMS) Rapid Mapping.

Each activation (e.g. EMSR517, floods in Germany July 2021) has areas of interest (AOIs) with vector packages
(zip) containing GeoJSON layers. For validation the flood model needs:
  *_observedEventA_*.json   flooded area / flood trace polygons
  *_areaOfInterestA_*.json  mapped area (compare only inside it)
  *_hydrographyA_*.json     normal water bodies (rivers, lakes)
Product links are on https://mapping.emergency.copernicus.eu/activations/<CODE>/ ("Vector Package (.zip)").
Source: Copernicus Emergency Management Service (© European Union).
"""
from __future__ import annotations

import glob
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://cems-mapping-website.s3.eu-west-1.amazonaws.com/static/activations/{code}/{product}_vector.zip"


def download_vector_package(code, product, out_dir):
    """Download and unpack one vector package, e.g. code='EMSR517',
    product='EMSR517_AOI15_GRA_MONIT01_r1_RTP01_v3'. Returns the folder with the GeoJSON files."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    zpath = out / f"{product}_vector.zip"
    if not zpath.exists():
        req = urllib.request.Request(BASE.format(code=code, product=product), headers={"User-Agent": "flood-data/0.1"})
        with urllib.request.urlopen(req, timeout=300) as r:
            zpath.write_bytes(r.read())
    target = out / product
    with zipfile.ZipFile(zpath) as z:
        for m in z.infolist():                      # unpack flat, only plain file names (no paths)
            name = Path(m.filename).name
            if name and not m.is_dir():
                (target / name).parent.mkdir(parents=True, exist_ok=True)
                (target / name).write_bytes(z.read(m))
    return target


def layers(package_dir):
    """Paths of the GeoJSON layers needed for validation."""
    def one(pat):
        hits = glob.glob(str(Path(package_dir) / pat))
        return hits[0] if hits else None
    return dict(observed=one("*observedEventA*.json"), area_of_interest=one("*areaOfInterestA*.json"),
                water=one("*hydrographyA*.json"))
