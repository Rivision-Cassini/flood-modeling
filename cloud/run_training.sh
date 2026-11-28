#!/usr/bin/env bash
# Training data for the Ahr emulator on a rented Linux machine with an NVIDIA GPU (MLX CUDA backend).
#
#   tar xzf flood_cloud_bundle.tar.gz && cd flood_cloud && bash cloud/run_training.sh
#
# Settings (environment variables, all optional):
#   N=150 SEED=1     design size and seed (must be the same on every machine that shares the design)
#   SHARD=1/3        only part 1 of 3 (when laptops help); default: all cases here
#   BATCH=8          cases at once on the GPU (default 8; big GPUs like H100: try 16-32)
#   TEST=1           only check the GPU and time one short case, then stop
# Results: training/ahr_s$SEED/case_*.npz  ->  copy back:  tar czf results.tar.gz training/
set -euo pipefail
N=${N:-150}; SEED=${SEED:-1}; BATCH=${BATCH:-8}
cd "$(dirname "$0")/.."

if [ ! -d .venv ]; then
  python3 -m venv .venv
  . .venv/bin/activate
  pip install -q -U pip
  pip install -q -e ".[cuda]"
else
  . .venv/bin/activate
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
python - <<'PY'
import time, mlx.core as mx
print("MLX", mx.__version__, "device:", mx.default_device())
a = mx.random.normal((4096, 4096)); mx.eval(a @ a); t = time.time(); mx.eval(a @ a); print(f"matmul check ok ({time.time()-t:.3f} s)")
PY

if [ "${TEST:-0}" = "1" ]; then
  # one case with a short wave: compare its runtime with the Mac (M1 Pro: about 60-120 s per Ahr case)
  python scripts/generate_training_data.py --region data/ahr/dgm1_20m -n 1 --seed 99 --gpu --batch 1 \
      --q-peak 950 950 --width-h 1.0 1.0 -o training/gpu_test
  exit 0
fi

python scripts/generate_training_data.py --region data/ahr/dgm1_20m -n "$N" --seed "$SEED" --gpu --batch "$BATCH" \
    ${SHARD:+--shard "$SHARD"} -o "training/ahr_s$SEED"
tar czf "results_s${SEED}${SHARD:+_${SHARD/\//of}}.tar.gz" "training/ahr_s$SEED"
echo "done -> results_s${SEED}${SHARD:+_${SHARD/\//of}}.tar.gz"
