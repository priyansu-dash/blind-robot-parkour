#!/usr/bin/env bash
# B5 (speed + success bootstrap) as the control, then C arms with the same base flags.
# Stops before the C runs if B5 s42 fails the slow-walking check.
set -u
cd "$(dirname "$0")/../.."
PY=/home/pd-2407/miniconda3/envs/drone_env/bin/python
A_WIN=logs/a1_A1_priv_s42/20261120_192136/ckpt_000400.pt
BASE="--level_cmd 2.0 --level_cmd_widen --sprint 0.2 2.0 --speed_gate 1.0 0.1 0.9 100 --speed_gate_relative --success_bootstrap"
SEEDS=42 phase_5_plus/scripts/train_queue.sh B5a "$A_WIN" "$BASE" "B5_succbs::"
CK=$(ls logs/a1_B5_succbs_s42/*/ckpt_000799.pt | tail -1)
if ! $PY phase_5_plus/scripts/slow_check.py "$CK" check_B5_s42; then echo "STOP: B5 s42 still stalls at 0.5 m/s"; exit 1; fi
SEEDS=43 phase_5_plus/scripts/train_queue.sh B5b "$A_WIN" "$BASE" "B5_succbs::"
phase_5_plus/scripts/train_queue.sh C "$A_WIN" "$BASE" \
  "C1_edge::--edge_penalty -1.0 --penalty_ramp 300" \
  "C2_zone::--zone_relief 0.3 --zone_energy=-5e-5" \
  "C3_gapdemote::--gap_demote"
for mode in "" "--level_cmd"; do
  out=logs/terrain_validation/B5C_select${mode:+_lvlcmd}
  $PY scripts/eval_terrain.py --runs "logs/a1_B5_*" "logs/a1_C*" --every 50 --levels 0 3 5 6 8 9 --episodes 10 \
    --seed_base 30000 --workers 24 $mode --out $out
  $PY phase_5_plus/scripts/summarize.py --terrain $out --select --top 15 > $out/table.md
done
echo "CHAIN_B5C_DONE"
