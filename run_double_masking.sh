#!/bin/bash
# Step 6 attacks again, now that every aggregation uses double masking
# (cohort_fl/secagg.py). Same design and bad actors as the earlier random-split
# attack run; results go to a separate folder so the earlier ones are kept.
#
#   bash run_double_masking.sh                      # ~30 min on the M4
#   bash run_double_masking.sh ~/Downloads/granular_fl
#
# Run it from a checkout of this branch. The first argument is the folder that
# holds .venv, data_full/ and results/ (default ~/Downloads/granular_fl).
M=${1:-$HOME/Downloads/granular_fl}
cd "$(dirname "$0")"
P=$M/.venv/bin/python
D=$M/data_full
R=$M/results
L=$R/cnn_logs
mkdir -p "$L"
Q=$L/queue.log
# Reuse the earlier run's settings (clip bound, victim, liar, poisoner) if it exists.
OLD=$R/attacks/random_one_skewed/torch_seed0/attacks.json
read CLIP VICTIM LIAR POISONER < <($P - "$OLD" <<'PY'
import json, sys
try:
    c = json.load(open(sys.argv[1]))["config"]
    print(c.get("clip") or 1.2, c.get("victim", 1), c.get("liar", 5), c.get("poisoner", 4))
except Exception:
    print(1.2, 1, 5, 4)
PY
)
echo "=== $(date '+%Y-%m-%d %H:%M:%S') START [$(git rev-parse --short HEAD)] double-masking attacks clip=$CLIP victim=$VICTIM liar=$LIAR poisoner=$POISONER" >> "$Q"
s=$SECONDS
$P step6_attacks.py --backend torch --design random_one_skewed --data "$D" --results "$R" \
   --clip "$CLIP" --victim "$VICTIM" --liar "$LIAR" --poisoner "$POISONER" --out-suffix _double \
   > "$L/dm_attacks.log" 2>&1
rc=$?
echo "=== $(date '+%Y-%m-%d %H:%M:%S') END rc=$rc $((SECONDS - s))s double-masking attacks" >> "$Q"
echo "results: $R/attacks/random_one_skewed/torch_seed0_double/attacks.md (rc=$rc)"
