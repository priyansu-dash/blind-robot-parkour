# Segment F: gaps

**Status:** code written and tested (commit `430c2c2`, merged); training follows segment E.

## 1. Diagnosis before any code (21 November)

The segment-A winner on the confirmation seeds (40000+, 40 episodes per level, 0.5–0.8 m/s; `logs/terrain_validation/A_confirm/episodes.csv`):

| gap level | width [m] | crossed | success | falls | timeouts |
|---|---|---|---|---|---|
| 0 | 0.05 | 22 | 20 | 12 | 6 |
| 1 | 0.09 | 16 | 16 | 14 | 9 |
| 2 | 0.13 | 12 | 11 | 16 | 12 |
| 3 | 0.17 | 15 | 14 | 24 | 2 |
| 4 | 0.21 | 13 | 13 | 25 | 0 |
| 5 | 0.24 | 7 | 7 | 31 | 1 |
| 6 | 0.28 | 2 | 2 | 38 | 0 |
| 7–9 | 0.32–0.40 | 1 | 1 | 91 | 24 |

The key finding: **gaps fail even at widths a normal stride steps over**. At 5 cm, 45 % of the episodes fail. The failure cause is `gap_fall` in almost every case: a foot (or the base) drops below the running surface between the lips. The trench is 0.5 m deep, so a foot that drops into it pitches the robot over. The median furthest point is 2.86 m, about where the front legs reach the gap (near lip at 2.5 m).

So the first problem is **foot placement** (step over the slot, not into it), and only from about 0.25 m on a jump. The gait generator's per-leg swing sees a gap ahead (`gap_ahead` in `_swing_lifts_per_leg`), but it only adds a fixed lift of 0.1 equivalent, and nothing places the foot beyond the far lip. Nothing in the reward penalizes a foot in the trench until the robot falls.

## 2. Code (commit `430c2c2`)

All terms act in gap episodes only, are added after the ≥ 0 clip (so they always act), and are off by default.

| flag | term |
|---|---|
| `--gap_foot W` (negative) | per second, W × number of feet below the surface (deeper than 2 cm) between the lips. The direct signal for the diagnosed failure |
| `--gap_land_bonus B` | one-off B when a front foot first touches down beyond the far lip (+2 cm). An earlier sub-goal than the crossing bonus at 3.2 m |
| `--gap_height W REF` | per second, W × clip((base height − REF)/0.1, 0, 1) while the base is within [near lip − 0.2, far lip + 0.1]. Rewards lifting the body over wide gaps (peak base height, §19 Phase-5.8) |

Segment C's `--gap_demote` (curriculum: reaching the gap without landing beyond it lowers the level) and edge penalty (both lips) complement these.

Code: `env._gap_rewards()`, called in `step()` after the clip. Columns `rew_gap_foot`, `rew_gap_land_bonus` and `rew_gap_height` are in `training_log.csv`.

Tests (`TestGapRewards`):
- off replays bit-identically;
- the landing bonus is paid exactly once;
- the height reward is clipped and windowed;
- the foot penalty fires when the feet drop into a wide gap;
- hurdle episodes get none of these terms.

## 3. Training

(filled in after the run)

## 4. Results

(filled in after the run)

## 5. Problems and fixes

(filled in after the run)
