#!/usr/bin/env bash
# Screening fine-tunes for jumping (gap terms, deeper gait-generator fade) from the D/E winner.
# Usage: chain_screen.sh BASE_CKPT "BASE_FLAGS"
set -u
cd "$(dirname "$0")/../.."
PY=/home/pd-2407/miniconda3/envs/drone_env/bin/python
BASE=$1; BFLAGS=$2
SPEED="--level_cmd 2.0 --level_cmd_widen --sprint 0.2 2.0 --speed_gate 1.4 0.1 0.9 100 --speed_gate_relative --success_bootstrap --cmd_range 0.4 0.8 --alive_cmd_ref 0.8"
GAP="--gap_foot -2.0 --gap_land_bonus 2.0 --gap_height 1.0 0.30"
FADE5="--cpg_fade 0.5 --cpg_fade_sched 0 300"
ITERS=400 phase_5_plus/scripts/train_queue.sh S "$BASE" "$SPEED" \
  "S0_ctrl::$BFLAGS" "S1_gap::$BFLAGS $GAP" "S2_fade05::$FADE5" "S3_gapfade::$GAP $FADE5"
CK="$BASE $(ls logs/a1_S*_s4[23]/*/ckpt_000200.pt logs/a1_S*_s4[23]/*/ckpt_000399.pt)"
$PY scripts/eval_terrain.py --checkpoints $CK --types gap --levels 0 2 3 4 5 6 7 8 9 --episodes 20 --seed_base 30000 \
  --workers 24 --out logs/terrain_validation/S_gap
$PY scripts/eval_terrain.py --checkpoints $CK --types flat hurdle step --levels 0 3 6 9 --episodes 20 --seed_base 30000 \
  --workers 24 --out logs/terrain_validation/S_hs
$PY scripts/eval_waypoint_iter2.py --seed_base 30000 --episodes 20 --cmd_range 0.5 0.8 --workers 24 --checkpoints $CK \
  --out logs/waypoint_v2_validation/S_route
echo "CHAIN_S_DONE"
