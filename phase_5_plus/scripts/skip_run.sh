#!/usr/bin/env bash
# Usage: skip_run.sh QUEUE_PID EXPERIMENT_PREFIX SEED_DIGIT
# While the queue runs, stop the training run a1_<PREFIX>_s4<SEED_DIGIT> as soon as it starts.
QPID=$1; NAME=$2; D=$3
while kill -0 "$QPID" 2>/dev/null; do
  pid=$(pgrep -f "^/home/pd-2407/miniconda3/envs/drone_env/bin/python scripts/train.py .*--experiment a1_${NAME}_s4[$D]")
  [ -n "$pid" ] && { kill $pid; echo "=== $(date +%H:%M) skipped ${NAME} s4${D}"; }
  sleep 15
done
