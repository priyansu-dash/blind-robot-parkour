#!/usr/bin/env bash
# Usage: confirm.sh SEG "CKPTS (all)" "CKPTS for --level_cmd (may be empty)"
# Confirmation on seeds 40000+: terrain at 0.5-0.8 m/s, terrain at level-tied commands, flat route suite.
set -u
cd "$(dirname "$0")/../.."
PY=/home/pd-2407/miniconda3/envs/drone_env/bin/python
SEG=$1; ALL=$2; LVL=$3
TV=logs/terrain_validation; V=logs/waypoint_v2_validation
$PY scripts/eval_terrain.py --checkpoints $ALL --seed_base 40000 --episodes 40 --workers 24 --out $TV/${SEG}_confirm
if [ -n "$LVL" ]; then
  $PY scripts/eval_terrain.py --checkpoints $LVL --types hurdle step gap --seed_base 40000 --episodes 40 --workers 24 \
    --level_cmd --out $TV/${SEG}_confirm_lvlcmd
fi
$PY scripts/eval_waypoint_iter2.py --seed_base 40000 --episodes 40 --cmd_range 0.5 0.8 --workers 24 --checkpoints $ALL \
  --out $V/${SEG}_flat_check
$PY phase_5_plus/scripts/summarize.py --terrain $TV/${SEG}_confirm --route $V/${SEG}_flat_check > $TV/${SEG}_confirm/table.md
[ -n "$LVL" ] && $PY phase_5_plus/scripts/summarize.py --terrain $TV/${SEG}_confirm_lvlcmd --route $V/${SEG}_flat_check \
  > $TV/${SEG}_confirm_lvlcmd/table.md
echo "CONFIRM_${SEG}_DONE"
