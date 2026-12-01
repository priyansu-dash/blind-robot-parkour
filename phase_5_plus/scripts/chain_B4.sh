#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/../.."
PY=/home/pd-2407/miniconda3/envs/drone_env/bin/python
WARM=logs/a1_B3_speed2_s43/20261122_003746/ckpt_000700.pt
phase_5_plus/scripts/train_queue.sh B4 "$WARM" "" \
  "B4_widen::--level_cmd 2.0 --level_cmd_widen --sprint 0.2 2.0 --speed_gate 1.4 0.1 0.9 100 --speed_gate_relative"
$PY scripts/eval_terrain.py --runs "logs/a1_B4_*" --every 50 --levels 0 3 5 6 8 9 --episodes 10 --seed_base 30000 \
  --workers 24 --out logs/terrain_validation/B4_select
$PY scripts/eval_terrain.py --runs "logs/a1_B4_*" --every 50 --levels 0 3 5 6 8 9 --types hurdle step gap --episodes 10 \
  --seed_base 30000 --workers 24 --level_cmd --out logs/terrain_validation/B4_select_lvlcmd
for d in B4_select B4_select_lvlcmd; do
  $PY phase_5_plus/scripts/summarize.py --terrain logs/terrain_validation/$d --select --top 12 > logs/terrain_validation/$d/table.md
done
echo "CHAIN_B4_DONE"
