#!/bin/bash
# Overnight run for the Ahr valley: training cases + emulator (20 m), then the July 2021 event at 10 m and the
# comparison with the Copernicus EMS flood map.
# Start in the background (keeps running when the terminal closes; the Mac stays awake while it runs):
#     nohup caffeinate -is bash scripts/overnight_ahr.sh > results/overnight_ahr.log 2>&1 &
# Progress:   tail -f results/overnight_ahr.log
# Stop:       pkill -f overnight_ahr.sh; pkill -f generate_training_data; pkill -f run_event
# Resumable: start again, finished training cases are skipped.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
EMS=data/ahr/emsr517/EMSR517_AOI15_GRA_MONIT01_r1_RTP01_v3

step() { echo; echo "===== $(date '+%H:%M:%S') $1"; }

step "1/4 training cases Ahr 20 m (80 cases, GPU)"
nice -n 10 $PY scripts/generate_training_data.py --region data/ahr/dgm1_20m -n 80 --gpu \
    -o training/ahr_dgm1_20m || echo "ERROR in step 1"

step "2/4 train the emulator"
nice -n 10 $PY scripts/train_emulator.py training/ahr_dgm1_20m -o models/emulator_ahr_20m.joblib \
    || echo "ERROR in step 2"

step "3/4 July 2021 event at 10 m (750 / 950 / 1150 m³/s, GPU)"
nice -n 10 $PY scripts/run_event.py data/ahr/dgm1_10m --q-peak 750 950 1150 --name "Ahr July 2021" \
    -o results/ahr_dgm1_10m_2021 || echo "ERROR in step 3"

step "4/4 comparison with Copernicus EMS EMSR517"
nice -n 10 $PY scripts/validate_ems.py results/ahr_dgm1_10m_2021 --ems "$EMS" --region data/ahr/dgm1_10m \
    || echo "ERROR in step 4"

step "DONE"
