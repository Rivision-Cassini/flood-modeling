"""Text-free map images (no titles, no place names) in the light look, in two formats:
clean/wide/  full valley, about 2.3:1, for images inside the project text
clean/16x9/  16:9 crops, for the TAIKAI gallery and slides
Reuses render_slide_maps.py from the scratchpad (path as first argument)."""
import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("m", sys.argv[1])
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
m.labels = lambda *a, **k: None          # no place names

base = Path(__file__).resolve().parent / "clean"

m.OUT = base / "wide"; m.OUT.mkdir(parents=True, exist_ok=True)
for f in (m.valley_depth, m.valley_arrival, m.validation, m.roads):
    f(); print("wide", f.__name__)

# 16:9 window over the valley (full domain height), centred a little west of the middle
(x0, x1), (y0, y1) = m.FULL
width = (y1 - y0) * 16 / 9
cx = 365500
m.FULL = ((cx - width / 2, cx + width / 2), (y0, y1))
m.OUT = base / "16x9"; m.OUT.mkdir(parents=True, exist_ok=True)
for f in (m.valley_depth, m.valley_arrival, m.validation, m.roads):
    f(); print("16x9", f.__name__)
