#!/usr/bin/env bash
# Whole-hind-leg contact penalty with a gap anchor to the base policy: fine-tunes of H2/2500,
# one after the other, each capped at 1.5 h; then selection.
set -u
cd "$(dirname "$0")/../.."
PY=/home/pd-2407/miniconda3/envs/drone_env/bin/python
BASE=logs/a1_H2_stumble_clear/20261123_150152/ckpt_002500.pt
SPEED="--level_cmd 2.0 --level_cmd_widen --sprint 0.2 2.0 --speed_gate 1.4 0.1 0.9 100 --speed_gate_relative --success_bootstrap --cmd_range 0.4 0.8 --alive_cmd_ref 0.8"
GAP="--gap_foot -2.0 --gap_land_bonus 2.0 --gap_height 1.0 0.27 --adaptive_levels 0.65 0.3 20 10"
COMMON="--waypoints --random_routes --no_route_curriculum --route_level 1.0 --height_scan --terrain \
  --terrain_reward --no_stall_terminate --swing_per_leg --stumble_calf --posture_reward --posture_v2 \
  --front_brace 0.2 --skill_obs --rear_lift_scale 1.4 --hind_clearance 2.5 --feet_stumble -5.0 1.5 \
  --posture_roll -20 --hip_sym -4 \
  --desired_kl 0.005 --std_cap 0.6 0.5 300 --terrain_weights 0.1 0.325 0.325 0.25 --terrain_initial_level 6 \
  --init_from $BASE --max_iter 20000 --save_interval 250 \
  --num_envs 256 --num_workers 24 --torch_threads 4 --privileged_critic $SPEED $GAP --seed 43"
for arm in "K1_hind5::--hind_contact -5.0 --gap_anchor $BASE 1.0" \
           "K2_hind15::--hind_contact -15.0 --gap_anchor $BASE 1.0"; do
  name=${arm%%::*}; flags=${arm#*::}
  echo "=== $(date '+%F %H:%M') $name: $flags"
  timeout --signal=INT 90m $PY scripts/train.py $COMMON $flags --experiment a1_$name
  sleep 20; pkill -f "python scripts/train.py.*a1_$name"; sleep 5
done
echo "=== $(date '+%F %H:%M') training done"
$PY scripts/eval_terrain.py --runs logs/a1_K1_hind5 logs/a1_K2_hind15 --every 500 --checkpoints $BASE \
  --types hurdle step gap --levels 6 7 8 9 --cmd_range 1.6 1.6 --episodes 20 --seed_base 30000 --workers 24 \
  --out logs/terrain_validation/K_select_v16
$PY scripts/eval_terrain.py --runs logs/a1_K1_hind5 logs/a1_K2_hind15 --every 500 --checkpoints $BASE \
  --levels 0 3 6 9 --episodes 10 --seed_base 30000 --workers 24 --out logs/terrain_validation/K_select
echo "CHAIN_K_DONE $(date '+%F %H:%M')"
