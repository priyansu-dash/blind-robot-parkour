#!/usr/bin/env bash
# Hind-leg scrape fix at speed: fine-tunes of O2/8000 with a stronger stumble penalty (plus a
# stronger hind-clearance reward in H2), one after the other, each capped at 1.5 h; then selection.
set -u
cd "$(dirname "$0")/../.."
PY=/home/pd-2407/miniconda3/envs/drone_env/bin/python
BASE=logs/a1_O2_gap27_adapt/20261123_072255/ckpt_008000.pt
SPEED="--level_cmd 2.0 --level_cmd_widen --sprint 0.2 2.0 --speed_gate 1.4 0.1 0.9 100 --speed_gate_relative --success_bootstrap --cmd_range 0.4 0.8 --alive_cmd_ref 0.8"
GAP="--gap_foot -2.0 --gap_land_bonus 2.0 --gap_height 1.0 0.27 --adaptive_levels 0.65 0.3 20 10"
COMMON="--waypoints --random_routes --no_route_curriculum --route_level 1.0 --height_scan --terrain \
  --terrain_reward --no_stall_terminate --swing_per_leg --stumble_calf --posture_reward --posture_v2 \
  --front_brace 0.2 --skill_obs --rear_lift_scale 1.4 --posture_roll -20 --hip_sym -4 \
  --desired_kl 0.005 --std_cap 0.6 0.5 300 --terrain_weights 0.1 0.325 0.325 0.25 --terrain_initial_level 6 \
  --init_from $BASE --max_iter 20000 --save_interval 250 \
  --num_envs 256 --num_workers 24 --torch_threads 4 --privileged_critic $SPEED $GAP --seed 43"
for arm in "H1_stumble::--hind_clearance 1.0 --feet_stumble -5.0 1.5" \
           "H2_stumble_clear::--hind_clearance 2.5 --feet_stumble -5.0 1.5"; do
  name=${arm%%::*}; flags=${arm#*::}
  echo "=== $(date '+%F %H:%M') $name: $flags"
  timeout --signal=INT 90m $PY scripts/train.py $COMMON $flags --experiment a1_$name
  sleep 20; pkill -f "train.py.*a1_$name"; sleep 5
done
echo "=== $(date '+%F %H:%M') training done"
$PY scripts/eval_terrain.py --runs logs/a1_H1_stumble logs/a1_H2_stumble_clear --every 500 --checkpoints $BASE \
  --types hurdle step gap --levels 6 7 8 9 --cmd_range 1.6 1.6 --episodes 20 --seed_base 30000 --workers 24 \
  --out logs/terrain_validation/H_select_v16
$PY scripts/eval_terrain.py --runs logs/a1_H1_stumble logs/a1_H2_stumble_clear --every 500 --checkpoints $BASE \
  --levels 0 3 6 9 --episodes 10 --seed_base 30000 --workers 24 --out logs/terrain_validation/H_select
echo "CHAIN_H_DONE $(date '+%F %H:%M')"
