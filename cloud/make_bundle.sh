#!/usr/bin/env bash
# Pack what a GPU server needs (code + prepared Ahr region, about 3 MB) into dist/flood_cloud_bundle.tar.gz
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf dist/flood_cloud && mkdir -p dist/flood_cloud/data/ahr dist/flood_cloud/scripts
cp -R src pyproject.toml README.md cloud dist/flood_cloud/
cp scripts/generate_training_data.py dist/flood_cloud/scripts/
cp -R data/ahr/dgm1_20m dist/flood_cloud/data/ahr/
find dist/flood_cloud -name "__pycache__" -prune -exec rm -rf {} +
rm -rf dist/flood_cloud/src/*.egg-info
tar czf dist/flood_cloud_bundle.tar.gz -C dist flood_cloud
ls -lh dist/flood_cloud_bundle.tar.gz
