#!/bin/bash
# The one design: entire PTB-XL MI / normal set, random split over 6 hospitals,
# only hospital 1 severely skewed (women only). CNN on the Mac (M4, MPS).
#
#   bash run_random_split.sh                      # everything, ~2 h
#   bash run_random_split.sh ~/Downloads/granular_fl
#
# Run it from a checkout of this branch. The first argument is the folder that
# holds .venv, data/ and results/ (default ~/Downloads/granular_fl).
# Logs: <folder>/results/cnn_logs/rs_*.log, progress in queue.log.
M=${1:-$HOME/Downloads/granular_fl}
cd "$(dirname "$0")"
P=$M/.venv/bin/python
D=$M/data_full
R=$M/results
L=$R/cnn_logs
mkdir -p "$L"
Q=$L/queue.log

step() {      # step <log name> <command ...>
  name=$1; shift
  echo "=== $(date '+%Y-%m-%d %H:%M:%S') START [$(git rev-parse --short HEAD)] $*" >> "$Q"
  s=$SECONDS
  "$@" > "$L/rs_$name.log" 2>&1; rc=$?
  echo "=== $(date '+%Y-%m-%d %H:%M:%S') END rc=$rc $((SECONDS - s))s $name" >> "$Q"
  return $rc
}

# 1. Entire dataset (11,908 patients), reusing the ECGs already in data/raw (~5 min).
#    If physionet.org is slow, add --mirror aws.
step 1_download $P step1_download.py --per-cell 0 --out "$D" --raw-dir "$M/data/raw" || exit 1
# 2. The one design: random split, hospital 1 = women only (seconds).
step 2_partition $P step1_partition.py --data "$D" || exit 1
# 2b. Counts per hospital x cohort, and the most evenly mixed hospital (seconds).
step 2b_hospitals $P report_hospitals.py --data "$D" --results "$R"
EVEN=$($P -c "import json; print(json.load(open('$R/hospitals/random_one_skewed/hospitals.json'))['even_example'])")
# 3. Contribution: 16 coalitions x 5 seeds, Shapley + leave-one-out (~50 min).
step 3_contribution $P exp_contribution.py --backend torch --design random_one_skewed --seeds 0 1 2 3 4 \
     --no-step4 --data "$D" --results "$R"
# 3b. The same inside two hospitals, each training alone: the skewed one (1, women only)
#     and the most evenly mixed one. Shapley, LOO, AUROC shares and the cohort-order
#     spread over all 24 orders, per hospital (~15 min each).
step 3b_hospital1 $P exp_contribution.py --backend torch --design random_one_skewed --seeds 0 1 2 3 4 \
     --no-step4 --hospital 1 --scope local --data "$D" --results "$R"
step 3c_hospital$EVEN $P exp_contribution.py --backend torch --design random_one_skewed --seeds 0 1 2 3 4 \
     --no-step4 --hospital "$EVEN" --scope local --data "$D" --results "$R"
# 4. Leave-one-out vs Shapley table (seconds).
step 4_loo $P summarize_loo.py "$R"/contribution/random_one_skewed__mi-natural*/torch
# 5. Training order: does the order in which hospitals train move the model and
#    the contribution? 3 modes x 6 orders x 2 seeds, no coalition retraining (~40 min).
step 5_order $P exp_institution_order.py --backend torch --designs random_one_skewed --orders 6 --seeds 0 1 \
     --no-shapley --tag _random_one_skewed --data "$D" --results "$R"
echo "=== $(date '+%Y-%m-%d %H:%M:%S') ALLDONE random split" >> "$Q"
