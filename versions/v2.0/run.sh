#!/bin/bash
# v2.0: the v1.0 model on the 1.5 deg grid, trained on 32 years (1980-2011), dev 2016, test 2017.
# Every step is skipped when its output exists, so the script can be started again after a stop.
#
#   pip install -r requirements.txt torch
#   bash versions/v2.0/run.sh                    # all steps
#   DEVICE=cpu STEPS=2 bash versions/v2.0/run.sh # a quick check of the steps (small)
#   LOCAL_ERA5=/path/to/ERA5_0p25 bash versions/v2.0/run.sh   # ERA5 already on this machine: coarsened here
#
# Settings (environment): DATA (data/era5_1p5), OUT (runs/v2.0), DEVICE (cuda), STEPS (600),
# SIX_YEARS (training years with the four times of a day, for the local correction; default 2004-2011),
# THREADS (8), FETCH_DAYS (0: whole years; a number: only the first days of every year, for a check),
# BATCH (auto: the training batch that fills GPU_FRAC=0.7 of the GPU's memory, at most BATCH_MAX=16; on a
# 96 GB GPU that is BATCH_MAX), TEST_BATCH (16), TEST_EVERY (6: every 6th training day fits the weights of the
# blend), LOCAL_BATCH (8),
# LOCAL_ERA5 (a folder of ERA5 on this machine, any regular lat-lon grid such as 0.25 deg: scripts/era5_from_local.py
# makes data/era5_1p5 from it, conservatively coarsened to the same 1.5 deg grid; what it cannot make is downloaded),
# LOCAL_WORKERS (4: years converted at the same time), CHECK_WB2 (1: compare the first days with the WeatherBench2
# 1.5 deg archive; 0 offline), DOWNLOAD (1; 0: never download, stop and list what is missing),
# for a small check also TRAIN_LEADS, DEV_DAYS, TEST_LIMIT, LOCAL_LEADS, TRAIN_YEARS, VERSIONS
set -euo pipefail
cd "$(dirname "$0")/../.."
DATA=${DATA:-data/era5_1p5}
OUT=${OUT:-runs/v2.0}
DEVICE=${DEVICE:-cuda}
STEPS=${STEPS:-600}
THREADS=${THREADS:-8}
FETCH_DAYS=${FETCH_DAYS:-0}
TRAIN_YEARS=${TRAIN_YEARS:-$(seq -s ' ' 1980 2011)}
SIX_YEARS=${SIX_YEARS:-$(seq -s ' ' 2004 2011)}
START=${START:-versions/v1.0/ontology.ttl}
DIRECT=${DIRECT:-versions/v1.0/direct.ttl}
TRAIN_LEADS=${TRAIN_LEADS:-1 2 3 5 7 10}
DEV_DAYS=${DEV_DAYS:-40}
TEST_LIMIT=${TEST_LIMIT:-0}
LOCAL_LEADS=${LOCAL_LEADS:-1 3 5 10}
BATCH=${BATCH:-auto}
BATCH_MAX=${BATCH_MAX:-16}
GPU_FRAC=${GPU_FRAC:-0.7}
TEST_BATCH=${TEST_BATCH:-16}
TEST_EVERY=${TEST_EVERY:-6}
LOCAL_BATCH=${LOCAL_BATCH:-8}
LOCAL_ERA5=${LOCAL_ERA5:-}
LOCAL_WORKERS=${LOCAL_WORKERS:-4}
CHECK_WB2=${CHECK_WB2:-1}
DOWNLOAD=${DOWNLOAD:-1}
export OC_TRAIN_YEARS="$TRAIN_YEARS" OC_DEVICE="$DEVICE" OMP_NUM_THREADS="$THREADS"
if [ "$DEVICE" = cpu ]; then  # on a CPU, glibc keeps the freed blocks of the substeps: memory grows by GBs per day
  export MALLOC_MMAP_THRESHOLD_=65536 MALLOC_ARENA_MAX=2
else  # fewer pieces of GPU memory left unused between the batches of different sizes (training, dev checks)
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
fi
PY="python -W ignore"
mkdir -p "$OUT"
log() { echo "[$(TZ=Asia/Seoul date '+%Y-%m-%d %H:%M KST')] $*" | tee -a "$OUT/run.log"; }

# 1 data: daily means of every year; the four times as well for SIX_YEARS, the dev and the test year
if [ -n "$LOCAL_ERA5" ]; then
  log "data from $LOCAL_ERA5"
  CMP=""; [ "$CHECK_WB2" = 1 ] && CMP="--compare-wb2"
  $PY scripts/era5_from_local.py --src "$LOCAL_ERA5" --out "$DATA" --years $TRAIN_YEARS 2016 2017 \
    --six-years $SIX_YEARS 2016 2017 --days "$FETCH_DAYS" --workers "$LOCAL_WORKERS" $CMP 2>&1 | tee -a "$OUT/local_era5.log"
fi
MISSING=$(for y in $TRAIN_YEARS 2016 2017; do [ -f "$DATA/$y.npy" ] || echo -n "$y.npy "; done
          for y in $SIX_YEARS 2016 2017; do [ -f "$DATA/${y}_6h.npy" ] || echo -n "${y}_6h.npy "; done
          [ -f "$DATA/static.npz" ] || echo -n "static.npz")
if [ -n "$MISSING" ]; then
  if [ "$DOWNLOAD" != 1 ]; then
    log "missing in $DATA (DOWNLOAD=0): $MISSING"; exit 1
  fi
  log "fetch from WeatherBench2: $MISSING"
  OTHER=$(for y in $TRAIN_YEARS; do [[ " $SIX_YEARS " == *" $y "* ]] || echo -n "$y "; done)
  [ -n "$OTHER" ] && $PY scripts/fetch_era5.py --grid 1p5 --out "$DATA" --days "$FETCH_DAYS" --years $OTHER
  $PY scripts/fetch_era5.py --grid 1p5 --out "$DATA" --days "$FETCH_DAYS" --both --years $SIX_YEARS 2016 2017
fi

# 2a the GPU: there, the same forecast as on the CPU, seconds per day, memory of a training step, the batch, hours
if [ "$DEVICE" != cpu ] && [ ! -f "$OUT/gpu_check.json" ]; then
  log "gpu check"
  $PY scripts/gpu_check.py --data "$DATA" --onto "$START" --out "$OUT/gpu_check.json" --device "$DEVICE" \
    --train-leads $TRAIN_LEADS --batch-max "$BATCH_MAX" --gpu-frac "$GPU_FRAC" --steps "$STEPS" --dev-days "$DEV_DAYS" \
    --threads "$THREADS" 2>&1 | tee "$OUT/gpu_check.log"
fi

# 2 the v1.0 transition compiled on this grid, trained further on the 32 years (loss: what the blend leaves)
if [ ! -f "$OUT/train/done" ]; then
  log "train $STEPS steps"
  $PY scripts/train_transition.py --data "$DATA" --init "$START" --out "$OUT/train" --device "$DEVICE" \
    --loss blend --leads $TRAIN_LEADS --batch "$BATCH" --batch-max "$BATCH_MAX" --gpu-frac "$GPU_FRAC" --lr 0.002 --every 3 --steps "$STEPS" --dev_every 30 --dev_days "$DEV_DAYS" \
    --threads "$THREADS" > "$OUT/train.log" 2>&1
  touch "$OUT/train/done"
fi

# 3 the 2017 score of the blend (persistence, the direct forecast, the transition; weights by scale)
if [ ! -f "$OUT/test/transition_test.json" ]; then
  log "test 2017"
  $PY scripts/transition_test.py --data "$DATA" --learned "$OUT/train/core.pt" --onto "$DIRECT" --out "$OUT/test" \
    --bands 0 1 4 8 --batch "$TEST_BATCH" --every "$TEST_EVERY" --limit "$TEST_LIMIT" --device "$DEVICE" > "$OUT/test.log" 2>&1
fi

# 4 the local correction: stencils, the four times of the initial day, the runs from 18 UTC (weights saved)
if [ ! -f "$OUT/local.json" ]; then
  log "local correction"
  $PY scripts/first_day_local.py --data "$DATA" --core "$OUT/train/core.pt" --out "$OUT/local.json" \
    --leads $LOCAL_LEADS --six-hourly --from-18utc --stream --fit-years $SIX_YEARS --batch "$LOCAL_BATCH" --device "$DEVICE" \
    --threads "$THREADS" --rows 'point' 'stencil 5x9 + four times' 'stencil 5x9 + four times + from 18 UTC' \
    --save-weights "$OUT/local_weights.npz" > "$OUT/local.log" 2>&1
fi

# 5 the learned numbers stored in the ontology (on the 1.5 deg mesh), and the model built again from it alone
if [ ! -f "$OUT/ontology_dynamic.ttl" ]; then
  log "store"
  $PY scripts/store_transition.py --data "$DATA" --core "$OUT/train/core.pt" --test "$OUT/test/transition_test.json" \
    --onto "$START" --out "$OUT/ontology_dynamic.ttl" > "$OUT/store.log" 2>&1
fi

# 6 the version record
log "version"
$PY scripts/make_version.py --version v2.0 --parent v1.0 --onto "$OUT/ontology_dynamic.ttl" --core "$OUT/train/core.pt" \
  --direct "$DIRECT" --test "$OUT/test/transition_test.json" --local "$OUT/local.json" \
  --local-weights "$OUT/local_weights.npz" --grid-deg 1.5 --train-years $TRAIN_YEARS --root "${VERSIONS:-versions}" \
  --commands "bash versions/v2.0/run.sh" > "$OUT/version.log" 2>&1
log "done: ${VERSIONS:-versions}/v2.0/manifest.json"
