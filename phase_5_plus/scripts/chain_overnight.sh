#!/usr/bin/env bash
# Overnight: two 3-hour PPO fine-tunes from one base, run one after the other, then selection.
# Usage: chain_overnight.sh BASE_CKPT
#   O1: F gap terms with a reachable height threshold (0.27), curriculum as before.
#   O2: the same plus adaptive per-type level windows (segment G).
set -u
cd "$(dirname "$0")/../.."
PY=/home/pd-2407/miniconda3/envs/drone_env/bin/python
BASE=$1
SPEED="--level_cmd 2.0 --level_cmd_widen --sprint 0.2 2.0 --speed_gate 1.4 0.1 0.9 100 --speed_gate_relative --success_bootstrap --cmd_range 0.4 0.8 --alive_cmd_ref 0.8"
GAP="--gap_foot -2.0 --gap_land_bonus 2.0 --gap_height 1.0 0.27"
COMMON="--waypoints --random_routes --no_route_curriculum --route_level 1.0 --height_scan --terrain \
  --terrain_reward --no_stall_terminate --swing_per_leg --stumble_calf --posture_reward --posture_v2 \
  --front_brace 0.2 --skill_obs --rear_lift_scale 1.4 --hind_clearance 1.0 --posture_roll -20 --hip_sym -4 \
  --desired_kl 0.005 --std_cap 1.0 0.5 600 --terrain_weights 0.2 0.3 0.25 0.25 --terrain_initial_level 4 \
  --init_from $BASE --max_iter 20000 --save_interval 250 \
  --num_envs 256 --num_workers 24 --torch_threads 4 --privileged_critic $SPEED $GAP"
for arm in "O1_gap27::--seed 42" "O2_gap27_adapt::--adaptive_levels 0.65 0.3 20 10 --seed 43"; do
  name=${arm%%::*}; flags=${arm#*::}
  echo "=== $(date '+%F %H:%M') $name: $flags"
  timeout --signal=INT 3h $PY scripts/train.py $COMMON $flags --experiment a1_$name
  sleep 20; pkill -f "train.py.*a1_$name" ; sleep 5
done
echo "=== $(date '+%F %H:%M') training done"
$PY scripts/eval_terrain.py --runs "logs/a1_O1_gap27" "logs/a1_O2_gap27_adapt" --every 1000 --checkpoints $BASE \
  --levels 0 3 5 6 8 9 --episodes 10 --seed_base 30000 --workers 24 --out logs/terrain_validation/O_select
$PY scripts/eval_terrain.py --runs "logs/a1_O1_gap27" "logs/a1_O2_gap27_adapt" --every 1000 --checkpoints $BASE \
  --types gap --levels 3 5 6 7 8 9 --cmd_range 1.6 1.6 --episodes 10 --seed_base 30000 --workers 24 \
  --out logs/terrain_validation/O_select_v16
$PY phase_5_plus/scripts/summarize.py --terrain logs/terrain_validation/O_select --select --top 20 \
  > logs/terrain_validation/O_select/table.md
echo "CHAIN_O_DONE $(date '+%F %H:%M')"
