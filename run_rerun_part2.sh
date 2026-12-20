#!/bin/bash
# Second half of run_rerun.sh, shortened after the first steps ran slower than
# planned: waits for a running step (pid $2) to finish, then runs
#   3. attacks, seeds 0-2 (A8 dropouts only on seed 0)
#   4. poisoning with Shapley, seeds 0-2
#   5. shuffled-group null, 10 shuffles, reusing the baseline of step 2
# and collects everything in results/rerun_outputs.
#
#   nohup bash run_rerun_part2.sh ~/Downloads/granular_fl <pid of the step-2 python> &
M=${1:-$HOME/Downloads/granular_fl}
WAIT=$2
cd "$(dirname "$0")"
P=$M/.venv/bin/python
D=$M/data_full
R=$M/results
L=$R/cnn_logs
O=$R/rerun_outputs
mkdir -p "$L" "$O"
Q=$L/queue.log
DES=random_one_skewed

step() {
  name=$1; shift
  echo "=== $(date '+%Y-%m-%d %H:%M:%S') START [$(git rev-parse --short HEAD)] $name: $*" >> "$Q"
  s=$SECONDS
  "$@" > "$L/rr_$name.log" 2>&1; rc=$?
  echo "=== $(date '+%Y-%m-%d %H:%M:%S') END rc=$rc $((SECONDS - s))s $name" >> "$Q"
  return $rc
}

if [ -n "$WAIT" ]; then
  echo "=== $(date '+%Y-%m-%d %H:%M:%S') part2 waiting for pid $WAIT (step 2)" >> "$Q"
  while kill -0 "$WAIT" 2>/dev/null; do sleep 30; done
  echo "=== $(date '+%Y-%m-%d %H:%M:%S') END (pid $WAIT exited) 2_checks" >> "$Q"
fi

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
for S in 0 1 2; do
  ONLY="A1 A2 A3 A6 A7"; [ "$S" = 0 ] && ONLY="A1 A2 A3 A6 A7 A8"
  step 3_attacks_seed$S $P step6_attacks.py --backend torch --design $DES --seed $S --data "$D" --results "$R" \
       --clip "$CLIP" --victim "$VICTIM" --poisoner "$POISONER" --only $ONLY --out-suffix _double
done
step 4_poisoning $P step6_attacks.py --backend torch --design $DES --seed 0 --data "$D" --results "$R" \
     --clip "$CLIP" --poisoner "$POISONER" --only A5 --a5-shapley-seeds 0 1 2 --out-suffix _double
BASE=$R/validation/${DES}__mi-natural/torch_checks/validation_suite.json
step 5_null $P exp_validate_estimator.py --backend torch --design $DES --seeds 0 1 2 --target OM \
     --permutations 10 --perm-seeds 0 --no-grad --skip P1 P2 --tag _null --baseline-from "$BASE" \
     --data "$D" --results "$R"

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
