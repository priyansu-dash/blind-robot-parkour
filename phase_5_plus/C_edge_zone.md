# Segment C: edge penalty, obstacle-zone relief and energy, gap demotion

**Status:** code done (commit `9e2478d`, 20 November); training **not started**. It is prepared below and waits for the next session, after the low-command stall from segment B is fixed (B document, section 8).

## 1. Goal

After segments A and B the robot crosses obstacles by stepping over them. Three things in the reward and curriculum work against a cleaner, more athletic crossing:
- feet landing on obstacle edges (slips, riser hits);
- the smoothness penalties charge exactly the motions a push-off needs;
- the gap curriculum never demotes an episode that fell into the gap.

## 2. Code (commit `9e2478d`)

| flag | effect |
|---|---|
| `--edge_penalty W` | per second, W × number of feet in contact within 5 cm (along x) of an obstacle edge (Extreme Parkour `feet_edge`); added after the ≥ 0 clip, logged as `rew_feet_edge` |
| `--penalty_ramp N` | the edge penalty starts at 0.2 of its weight and reaches full weight after N updates (runner → `set_runtime(penalty_ramp=...)`) |
| `--zone_relief S` | inside the obstacle zone, the torque, joint-acceleration, action-rate and action-magnitude penalties are multiplied by S |
| `--zone_energy W` | inside the zone, W × positive mechanical power Σ max(τ·q̇, 0); braking is free |
| `--gap_demote` | a gap episode that reaches the gap but does not land beyond it lowers the level |

Calibration (best policy at the time; hurdle and step L3/L6 and gap L3, in-zone steps):
- per step, torque −1.8e-4, joint acceleration −2.2e-3, action rate −1.2e-3;
- the penalties that resist a push-off are joint acceleration and action rate, so the relief scales all four;
- mean positive power is 197 W, so `--zone_energy=-5e-5` costs about the same as the torque term on the current gait.

Old checkpoints replay bit-identically (120 reference episodes). Tests: `test_zone_rewards.py`.

## 3. Prepared training (not run)

The warm start is the segment-B winner, `B_WIN`. If the low-command fix (B5) produces a speed policy that meets the specification, it replaces B0 s42/250 here, together with its speed flags.
```bash
B_WIN=logs/a1_B0_ctrl_s42/20261121_231249/ckpt_000250.pt
B_FLAGS=""      # B0 is the control arm: no speed flags
nohup phase_5_plus/scripts/train_queue.sh C "$B_WIN" "$B_FLAGS" \
  "C1_edge::--edge_penalty -1.0 --penalty_ramp 300" \
  "C2_zone::--zone_relief 0.3 --zone_energy=-5e-5" \
  "C3_gapdemote::--gap_demote" > logs/queue/train_C.log 2>&1 &
# afterwards:
phase_5_plus/scripts/select.sh C "logs/a1_C*"
```

## 4. Results

(after training)
