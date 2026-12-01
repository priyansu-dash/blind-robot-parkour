#!/usr/bin/env bash
# Slow-command fine-tunes (F) -> pick base -> segments D, E, D+E with a control -> selection.
set -u
cd "$(dirname "$0")/../.."
PY=/home/pd-2407/miniconda3/envs/drone_env/bin/python
B5=logs/a1_B5_succbs_s42/20261122_023749/ckpt_000750.pt
SPEED="--level_cmd 2.0 --level_cmd_widen --sprint 0.2 2.0 --speed_gate 1.4 0.1 0.9 100 --speed_gate_relative --success_bootstrap"
# 1. F: 300-update fine-tunes from B5 s42/750 (the cap continues from 1.4)
ITERS=300 phase_5_plus/scripts/train_queue.sh F "$B5" "$SPEED" \
  "F1_cmd04::--cmd_range 0.4 0.8" \
  "F2_alive::--alive_cmd_ref 0.8" \
  "F3_both::--cmd_range 0.4 0.8 --alive_cmd_ref 0.8"
FCK=$(ls logs/a1_F*_s4[23]/*/ckpt_000299.pt)
$PY phase_5_plus/scripts/pick_base.py --out logs/terrain_validation/F_pick $B5 $FCK || exit 1
BASE=$(cat logs/terrain_validation/F_pick/base.txt)
# the base's own fix flags are carried into D/E
FLAGS=""
case "$BASE" in
  *F1_cmd04*) FLAGS="--cmd_range 0.4 0.8" ;;
  *F2_alive*) FLAGS="--alive_cmd_ref 0.8" ;;
  *F3_both*)  FLAGS="--cmd_range 0.4 0.8 --alive_cmd_ref 0.8" ;;
esac
echo "=== base $BASE flags: $FLAGS"
# train_queue.sh puts --cmd_range 0.5 0.8 in its common flags; a later --cmd_range overrides it (argparse).
PRIOR="--takeoff_prior 0.15 0.3 0.1 0.2 0.4 0.4 0.3 --prior_fade 300 600 --prior_types hurdle gap"
FADE="--cpg_fade 0.6 --cpg_fade_sched 0 400"
phase_5_plus/scripts/train_queue.sh DE "$BASE" "$SPEED $FLAGS" \
  "DE0_ctrl::" "D1_prior::$PRIOR" "E1_fade::$FADE" "DE1_both::$PRIOR $FADE"
for mode in "" "--level_cmd"; do
  out=logs/terrain_validation/DE_select${mode:+_lvlcmd}
  $PY scripts/eval_terrain.py --runs "logs/a1_DE0_*" "logs/a1_D1_*" "logs/a1_E1_*" "logs/a1_DE1_*" --every 50 \
    --levels 0 3 5 6 8 9 --episodes 10 --seed_base 30000 --workers 24 $mode --out $out
  $PY phase_5_plus/scripts/summarize.py --terrain $out --select --top 20 > $out/table.md
done
echo "CHAIN_FDE_DONE"
