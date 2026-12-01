#!/usr/bin/env bash
# Usage: select.sh SEG "RUN_GLOB" [extra eval_terrain args]
# Waits for logs/queue/train_SEG.log to report SEGMENT_SEG_DONE, then runs checkpoint selection
# (seeds 30000+, every 50th checkpoint, levels 0/3/5/6/8/9, 10 episodes per cell).
set -u
cd "$(dirname "$0")/../.."
SEG=$1; GLOB=$2; shift 2
PY=/home/pd-2407/miniconda3/envs/drone_env/bin/python
until grep -q "SEGMENT_${SEG}_DONE" logs/queue/train_${SEG}.log 2>/dev/null; do sleep 60; done
$PY scripts/eval_terrain.py --runs $GLOB --every 50 --levels 0 3 5 6 8 9 --episodes 10 --seed_base 30000 \
  --workers 24 --out logs/terrain_validation/${SEG}_select "$@"
$PY phase_5_plus/scripts/summarize.py --terrain logs/terrain_validation/${SEG}_select --select --top 15 \
  > logs/terrain_validation/${SEG}_select/table.md
echo "SELECT_${SEG}_DONE"
