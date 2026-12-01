#!/usr/bin/env bash
# Generic segment queue. Usage:
#   train_queue.sh SEG WARM_CKPT "CARRIED_FLAGS" "NAME1::FLAGS1" "NAME2::FLAGS2" ...
# Runs every arm for seeds $SEEDS (default "42 43"), one run at a time, then prints SEGMENT_<SEG>_DONE.
set -u
cd "$(dirname "$0")/../.."
PY=/home/pd-2407/miniconda3/envs/drone_env/bin/python
SEG=$1; WARM=$2; CARRY=$3; shift 3
SEEDS=${SEEDS:-"42 43"}
ITERS=${ITERS:-800}
COMMON="--waypoints --random_routes --no_route_curriculum --route_level 1.0 --height_scan --terrain \
  --terrain_reward --no_stall_terminate --swing_per_leg --stumble_calf --posture_reward --posture_v2 \
  --front_brace 0.2 --skill_obs --rear_lift_scale 1.4 --hind_clearance 1.0 --posture_roll -20 --hip_sym -4 \
  --desired_kl 0.005 --std_cap 1.0 0.5 600 --terrain_weights 0.2 0.3 0.25 0.25 --terrain_initial_level 4 \
  --init_from $WARM --cmd_range 0.5 0.8 --max_iter $ITERS --save_interval 50 \
  --num_envs 256 --num_workers 24 --torch_threads 4 --privileged_critic $CARRY"
for s in $SEEDS; do
  for arm in "$@"; do
    name=${arm%%::*}; flags=${arm#*::}
    echo "=== $(date +%H:%M) $name s$s: $flags"
    $PY scripts/train.py $COMMON $flags --seed $s --experiment a1_${name}_s$s
  done
done
echo "SEGMENT_${SEG}_DONE"
