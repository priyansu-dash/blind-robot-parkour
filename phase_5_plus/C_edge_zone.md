# Segment C: edge penalty, obstacle-zone relief and energy, gap demotion

**Status:** trained and evaluated (22 November) together with B5. Result: no C term gives a reliable gain over the B5 control. C3 (gap demotion) gives the best single checkpoint and slightly better gaps; C1 (edge penalty) is worse.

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

## 3. Training (as run, 22 November)

Combined with B5 (`scripts/chain_B5C.sh`):
- every C arm uses the B5 base flags (speed up to 2.0 m/s, widened commands, relative speed gate, `--success_bootstrap`) plus its single C change;
- every run warm-starts from the segment-A winner, seeds 42 and 43;
- B5 itself is the control;
- the C runs started only after B5 seed 42 passed the go/no-go check.

| arm | added flags |
|---|---|
| C1 | `--edge_penalty -1.0 --penalty_ramp 300` |
| C2 | `--zone_relief 0.3 --zone_energy=-5e-5` |
| C3 | `--gap_demote` |

The laptop suspended for 8 hours during the selection (05:17–13:12); nothing was lost. Unattended runs now use `systemd-inhibit`.

## 3b. Originally prepared commands (from the B0 winner; superseded by the combined run)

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

**Selection** (seeds 30000+, every 50th checkpoint, levels 0/3/5/6/8/9, 10 episodes per cell). Mean obstacle success over each run's checkpoints after update 0; an arm is ranked by its worse seed:

| arm | 0.5–0.8 m/s: s42 / s43 | level-tied: s42 / s43 | worse seed (0.5–0.8 / level-tied) |
|---|---|---|---|
| **B5 control** | 0.573 / 0.546 | 0.569 / 0.597 | **0.546 / 0.569** |
| C1 edge | 0.486 / 0.541 | 0.503 / 0.547 | 0.486 / 0.503 |
| C2 zone | 0.520 / 0.591 | 0.532 / 0.568 | 0.520 / 0.532 |
| C3 gap demotion | 0.533 / 0.594 | 0.510 / 0.573 | 0.533 / 0.510 |

The targeted metrics, as means over all checkpoints of both seeds at 0.5–0.8 m/s:

| arm | hurdle | step | gap | edge touchdowns per episode | peak over the obstacle at L6+ [m] |
|---|---|---|---|---|---|
| B5 | 0.692 | **0.784** | 0.203 | **6.97** | 0.207 |
| C1 | 0.662 | 0.722 | 0.157 | 7.38 | 0.218 |
| C2 | **0.701** | 0.748 | 0.217 | 7.20 | 0.212 |
| C3 | 0.678 | 0.777 | **0.234** | 7.11 | 0.212 |

**Confirmation** (seeds 40000+, levels 0/3/6/9, 40 episodes per cell; the B5 rows are in `B_run_up_speed.md` section 10):

| policy | flat | hurdle | step | gap | obstacle (0.5–0.8) | L6–9 | obstacle (level-tied) | route |
|---|---|---|---|---|---|---|---|---|
| C2 s43/700 | 0.85 | 0.82 | 0.82 | 0.25 | 0.631 | 0.73 | 0.656 | 0.87 |
| C2 s43/750 | 0.88 | 0.82 | 0.81 | 0.29 | 0.638 | 0.72 | 0.679 | 0.88 |
| **C3 s43/650** | 0.88 | 0.81 | 0.83 | **0.31** | **0.652** | **0.75** | 0.698 | 0.89 |
| B5 s42/750 (control) | 0.88 | 0.78 | 0.89 | 0.22 | 0.629 | 0.74 | **0.710** | **0.91** |

## 5. Problems found

| term | intended effect | observed | verdict |
|---|---|---|---|
| C1 edge penalty | fewer edge touchdowns | touchdowns slightly up (7.38 vs 6.97); success down on every type | not helpful as configured. The 5 cm mask probably covers the take-off and landing strip a fast step-over must use. Revisit with a smaller mask or a lower weight |
| C2 zone relief + energy | stronger push-off, higher peak | peak unchanged (0.21 m); success about neutral | no effect on jumping. The terms remove a cost, but nothing creates a jump |
| C3 gap demotion | honest gap curriculum, better gaps | training gap level 2.7 at 40 % crossing (others: 5–6 at 8–22 %); gap success 0.234 vs 0.203 | the curriculum works; the gain is within the noise. Kept as a candidate |

None of the C terms changes the peak base height over obstacles (0.17–0.21 m in every segment). Getting off the ground remains the job of D (take-off prior) and E (gait-generator fade).

**Best checkpoints after B5/C** (neither meets the route requirement yet, see B section 10):
- `logs/a1_B5_succbs_s42/20261122_023749/ckpt_000750.pt`: route 0.91, level-tied obstacle 0.710;
- `logs/a1_C3_gapdemote_s43/20261122_043916/ckpt_000650.pt`: route 0.89, standard obstacle 0.652.
