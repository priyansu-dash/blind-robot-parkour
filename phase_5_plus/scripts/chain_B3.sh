#!/usr/bin/env bash
# After the running B0 s43 run: merge the E-G + gate-fix code, check replay, run B3, then select all of B.
set -u
cd "$(dirname "$0")/../.."
PY=/home/pd-2407/miniconda3/envs/drone_env/bin/python
WAIT_PID=$1
while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
echo "=== $(date +%H:%M) B0 s43 finished; merging phase5-EH"
git merge --ff-only phase5-EH || { echo "MERGE FAILED"; exit 1; }
$PY phase_5_plus/scripts/replay_check.py --ref logs/terrain_validation/A_confirm \
  --checkpoint logs/a1_A1_priv_s42/20261120_192136/ckpt_000400.pt || { echo "REPLAY CHECK FAILED"; exit 1; }
A_WIN=logs/a1_A1_priv_s42/20261120_192136/ckpt_000400.pt
phase_5_plus/scripts/train_queue.sh B "$A_WIN" "" \
  "B3_speed2::--level_cmd 2.0 --sprint 0.2 2.0 --speed_gate 1.0 0.1 0.9 100 --speed_gate_relative"
$PY scripts/eval_terrain.py --runs "logs/a1_B*" --every 50 --levels 0 3 5 6 8 9 --episodes 10 --seed_base 30000 \
  --workers 24 --out logs/terrain_validation/B_select
$PY phase_5_plus/scripts/summarize.py --terrain logs/terrain_validation/B_select --select --top 15 \
  > logs/terrain_validation/B_select/table.md
echo "CHAIN_B3_DONE"
