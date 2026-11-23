# Segment H: final gate

**Status:** done, 23 November (`phase_5_plus/scripts/gate_H.sh`, run once).

The final policy is scored once on the reserved seeds 50000+:
- obstacle courses at the standard 0.5–0.8 m/s and at its level-tied commands;
- hurdle, step and gap levels 6–9 at a fixed 1.6 m/s;
- the flat route suite.

It is compared against the segment-A winner, s44/650 (the pre-segment best) and the zero-residual gait generator.

## Result (seeds 50000+, 40 episodes per cell, run once)

Final policy: **K1/1000** `logs/a1_K1_hind5/20261123_173024/ckpt_001000.pt` (`G_adaptive_curriculum.md` §6). Outputs: `logs/terrain_validation/H_final*`, `logs/waypoint_v2_validation/H_final_flat`.

**0.5–0.8 m/s** (the Phase 3 specification), success rate:

| policy | flat | hurdle | step | gap | obstacle | L6–9 | route | hurdle/step contacts | falls |
|---|---|---|---|---|---|---|---|---|---|
| **K1/1000 (final)** | **1.00** | **0.96** | **0.99** | **0.86** | **0.938** | **0.96** | **1.00** | 2.20 | 1.9 % |
| A1 s42/400 (segment A) | 0.97 | 0.71 | 0.74 | 0.26 | 0.571 | 0.54 | 0.97 | 8.27 | 11.9 % |
| s44/650 (pre-segment best) | 0.88 | 0.59 | 0.54 | 0.29 | 0.473 | 0.34 | 0.78 | 7.08 | 22.2 % |
| zero-residual gait generator | 0.30 | 0.02 | 0.06 | 0.04 | 0.040 | 0.00 | 0.94 | 19.19 | 1.9 % |

K1/1000 per level (L0/3/6/9): hurdle 1.00/0.97/0.95/0.93, step 1.00/1.00/1.00/0.97, gap 0.90/0.88/0.88/0.78.

**Level-tied commands** (training-only commands, reported separately): obstacle 0.950; hurdle 1.00/0.95/0.97/0.95, step 1.00/1.00/0.95/0.95, gap 0.90/0.93/0.95/0.85.

**Fixed 1.6 m/s, levels 6/7/8/9:** obstacle 0.971; hurdle 0.95/0.95/0.95/0.97, step 1.00/1.00/0.97/0.93, gap 1.00/0.97/0.97/0.97; 3.23 hurdle/step contacts per episode, 1.3 % falls.

**Reading.** The reserved-seed numbers match the 40000+ confirmation (obstacle 0.938 vs 0.958, route 1.00 vs 1.00), so selection did not overfit. Against the pre-segment best, obstacle success rises from 0.473 to 0.938 and level 6–9 hurdle/step success from 0.34 to 0.96; widest-gap success (40 cm) from 0.00 to 0.78 at 0.5–0.8 m/s and 0.97 at 1.6 m/s. The robot still crosses with long, fast strides (peak base height over the obstacle about 0.22 m), not ballistic jumps, and hind legs still touch obstacle faces about 2–3 times per episode.

