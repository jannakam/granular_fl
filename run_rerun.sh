#!/bin/bash
# Paper revision runs (CNN, the paper's design: entire MI/normal set, random split,
# hospital 1 women only). Run on the Mac from a checkout of this branch:
#
#   bash run_rerun.sh ~/Downloads/granular_fl          # ~8 h on the M4
#
# The first argument is the folder that holds .venv, data_full/ and results/.
# Progress: <folder>/results/cnn_logs/queue.log; logs rr_*.log next to it.
# Everything the paper needs is copied to <folder>/results/rerun_outputs/.
#
#  1. approximations  cheaper estimates (permutation sampling, one-run group
#                     reconstruction) scored against the exact CNN Shapley table
#  2. checks          known answers with the CNN: older men's labels scrambled at
#                     0/25/50/100 %, and older men's MI cases removed (3 seeds)
#  3. attacks         the attack suite under double masking, seeds 0-4
#                     (A1 collusion, A2 dropout misuse, A3 inference, A6 membership,
#                     A7 update noise, A8 dropouts in the code's numbering)
#  4. poisoning       hospital 4 flips half its older men's labels: Shapley
#                     honest vs poisoned, 3 seeds
#  5. null            shuffled-group null: 20 shuffles of the group labels
M=${1:-$HOME/Downloads/granular_fl}
cd "$(dirname "$0")"
P=$M/.venv/bin/python
D=$M/data_full
R=$M/results
L=$R/cnn_logs
O=$R/rerun_outputs
mkdir -p "$L" "$O"
Q=$L/queue.log
DES=random_one_skewed

step() {      # step <log name> <command ...>
  name=$1; shift
  echo "=== $(date '+%Y-%m-%d %H:%M:%S') START [$(git rev-parse --short HEAD)] $name: $*" >> "$Q"
  s=$SECONDS
  "$@" > "$L/rr_$name.log" 2>&1; rc=$?
  echo "=== $(date '+%Y-%m-%d %H:%M:%S') END rc=$rc $((SECONDS - s))s $name" >> "$Q"
  return $rc
}

# Settings of the earlier CNN attack run (clip bound for the count noise, victim, poisoner).
OLD=$R/attacks/$DES/torch_seed0/attacks.json
read CLIP VICTIM POISONER < <($P - "$OLD" <<'PY'
import json, sys
try:
    c = json.load(open(sys.argv[1]))["config"]
    print(c.get("clip") or 1.2, c.get("victim", 1), c.get("poisoner", 4))
except Exception:
    print(1.2, 1, 4)
PY
)

# 1. Approximations (~20 min). Reuses the exact table of the 5-seed contribution run.
step 1_approx $P exp_approximations.py --backend torch --design $DES --seeds 0 1 2 3 4 \
     --table "$R/contribution/${DES}__mi-natural/torch/coalitions.csv" --data "$D" --results "$R"
# 2. Known-answer checks with the CNN (~2 h).
step 2_checks $P exp_validate_estimator.py --backend torch --design $DES --seeds 0 1 2 --target OM \
     --noise-levels 0,0.25,0.5,1 --no-grad --skip P3 --tag _checks --data "$D" --results "$R"
# 3. Attack suite, five seeds (~20 min each).
for S in 0 1 2 3 4; do
  step 3_attacks_seed$S $P step6_attacks.py --backend torch --design $DES --seed $S --data "$D" --results "$R" \
       --clip "$CLIP" --victim "$VICTIM" --poisoner "$POISONER" --only A1 A2 A3 A6 A7 A8 --out-suffix _double
done
# 4. Poisoning with Shapley, honest vs poisoned, three seeds (~1 h).
step 4_poisoning $P step6_attacks.py --backend torch --design $DES --seed 0 --data "$D" --results "$R" \
     --clip "$CLIP" --poisoner "$POISONER" --only A5 --a5-shapley-seeds 0 1 2 --out-suffix _double
# 5. Shuffled-group null, 20 shuffles x 1 seed (~3 h).
step 5_null $P exp_validate_estimator.py --backend torch --design $DES --seeds 0 1 2 --target OM \
     --permutations 20 --perm-seeds 0 --no-grad --skip P1 P2 --tag _null --data "$D" --results "$R"

# Collect.
cp "$R/approximations/$DES/torch/"approximations.* "$O/" 2>/dev/null
for t in checks null; do
  for f in "$R/validation/${DES}__mi-natural/torch_$t/"validation_suite.*; do cp "$f" "$O/${t}_$(basename "$f")"; done
done
for d in "$R/attacks/$DES/"torch_seed*_double; do
  b=$(basename "$d"); cp "$d/attacks.json" "$O/$b.json"; cp "$d/attacks.md" "$O/$b.md"
done
cp "$R/contribution/${DES}__mi-natural/torch/"contribution.json "$O/" 2>/dev/null
cp "$R/contribution/${DES}__mi-natural/torch/"coalitions.csv "$O/" 2>/dev/null
cp "$Q" "$O/queue.log"
echo "=== $(date '+%Y-%m-%d %H:%M:%S') ALLDONE rerun" >> "$Q"
