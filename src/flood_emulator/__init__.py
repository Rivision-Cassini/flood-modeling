"""flood-emulator: fast surrogate of the flood model (flood_modeling).

  dataset.py   training data: many simulations with varied parameters (Latin hypercube), CPU or GPU
  emulator.py  FloodEmulator: PCA of the maximum-depth maps + Gaussian process / MLP ensemble, with
               calibrated uncertainty and flood probability; about 1-5 ms per map

The emulator is only valid for the region and parameter ranges it was trained on.
"""
__version__ = "0.1.0"
