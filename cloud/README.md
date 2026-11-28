# Emulator training data on a rented GPU

The training simulations for the Ahr emulator run on any NVIDIA GPU under Linux through the CUDA backend of MLX
(`mlx[cuda12]`, needs Ubuntu 22.04 or newer and CUDA 12). Everything the server needs is in one 2-3 MB file.

## 1. Bundle (on the Mac)

```bash
bash cloud/make_bundle.sh          # -> dist/flood_cloud_bundle.tar.gz (code + prepared Ahr region)
```

## 2. Server (example: RunPod)

1. Pod with one GPU (H100 PCIe or RTX 4090), template with Ubuntu 22.04 + CUDA 12 (e.g. "RunPod PyTorch"),
   20 GB container disk.
2. Open the Jupyter file browser of the pod, upload `flood_cloud_bundle.tar.gz`, open a terminal.
3. Test (installs, checks the GPU, times one case; the Mac needs 66 s for this case):

   ```bash
   tar xzf flood_cloud_bundle.tar.gz && cd flood_cloud
   TEST=1 bash cloud/run_training.sh
   ```

4. Full run, keeps running when the browser is closed:

   ```bash
   N=150 SEED=1 BATCH=16 nohup bash cloud/run_training.sh > train.log 2>&1 &
   tail -f train.log                  # progress, one line per finished case
   ```

5. Download `results_s1.tar.gz` (Jupyter file browser), then **stop and delete the pod** (stopped pods still
   cost storage).

Settings: `N`, `SEED` (same on all machines sharing one design), `SHARD=k/m` (only part k of m, e.g. when the
laptops help), `BATCH` (cases at once on the GPU; 8 by default, try 16-32 on an H100).

## 3. Training (on the Mac)

```bash
tar xzf results_s1.tar.gz                               # -> training/ahr_s1/
python scripts/train_emulator.py training/ahr_dgm1_20m training/ahr_s1 -o models/emulator_ahr_20m.joblib
```
