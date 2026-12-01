#!/usr/bin/env bash
# Segment H: final gate for ONE chosen policy (run once; seeds 50000+ are reserved).
# Usage: gate_H.sh FINAL_CKPT
# Compares against s44/650 (previous best), the segment-A winner and the zero-residual gait
# generator on the reserved seeds, at the standard commands (0.5-0.8 m/s) and at the
# checkpoint's level-tied commands, at a fixed 1.6 m/s (levels 6-9), plus the flat route suite.
set -eu
cd "$(dirname "$0")/../.."
PY=/home/pd-2407/miniconda3/envs/drone_env/bin/python
FINAL=$1
BEST=logs/a1_hind_L4_s44/20261112_230711/ckpt_000650.pt
A_WIN=logs/a1_A1_priv_s42/20261120_192136/ckpt_000400.pt
P4=logs/a1_waypoint_scan_flat_s42/20261109_211615/ckpt_000700.pt
TV=logs/terrain_validation; V=logs/waypoint_v2_validation
$PY scripts/eval_terrain.py --final_test --seed_base 50000 --episodes 40 --workers 24 \
  --checkpoints $FINAL $A_WIN $BEST --cpg_reference $P4 --out $TV/H_final
$PY scripts/eval_terrain.py --final_test --seed_base 50000 --episodes 40 --workers 24 --level_cmd \
  --checkpoints $FINAL --out $TV/H_final_lvlcmd
$PY scripts/eval_terrain.py --final_test --seed_base 50000 --episodes 40 --workers 24 --cmd_range 1.6 1.6 \
  --types hurdle step gap --levels 6 7 8 9 --checkpoints $FINAL --out $TV/H_final_v16
$PY scripts/eval_waypoint_iter2.py --final_test --seed_base 50000 --episodes 40 --workers 24 --cmd_range 0.5 0.8 \
  --checkpoints $P4 $FINAL $A_WIN $BEST --out $V/H_final_flat
$PY phase_5_plus/scripts/summarize.py --terrain $TV/H_final --route $V/H_final_flat > $TV/H_final/table.md
echo "GATE_H_DONE"
