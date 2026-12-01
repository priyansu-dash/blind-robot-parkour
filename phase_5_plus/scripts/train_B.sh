#!/usr/bin/env bash
# Segment B: six runs, one after another (each uses all cores).
set -u
cd "$(dirname "$0")/../.."
PY=/home/pd-2407/miniconda3/envs/drone_env/bin/python
A_WIN=logs/a1_A1_priv_s42/20261120_192136/ckpt_000400.pt
COMMON="--waypoints --random_routes --no_route_curriculum --route_level 1.0 --height_scan --terrain \
  --terrain_reward --no_stall_terminate --swing_per_leg --stumble_calf --posture_reward --posture_v2 \
  --front_brace 0.2 --skill_obs --rear_lift_scale 1.4 --hind_clearance 1.0 --posture_roll -20 --hip_sym -4 \
  --desired_kl 0.005 --std_cap 1.0 0.5 600 --terrain_weights 0.2 0.3 0.25 0.25 --terrain_initial_level 4 \
  --init_from $A_WIN --cmd_range 0.5 0.8 --max_iter 800 --save_interval 50 \
  --num_envs 256 --num_workers 24 --torch_threads 4 --privileged_critic"
SPEED="--level_cmd 1.5 --sprint 0.2 1.5 --speed_gate 1.0 0.1 0.85 100"
for s in 42 43; do
  $PY scripts/train.py $COMMON --seed $s --experiment a1_B0_ctrl_s$s
  $PY scripts/train.py $COMMON $SPEED --seed $s --experiment a1_B1_speed_s$s
  $PY scripts/train.py $COMMON $SPEED --posture_residual_scope obstacle --seed $s --experiment a1_B2_speedfree_s$s
done
echo "SEGMENT_B_DONE"
