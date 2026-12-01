# Segment F: gaps

**Status:** screened 22 November (400-update fine-tunes from the best policy). The gap terms give no clear gain over plain continued training at this length; continued training alone starts to solve wide gaps.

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

## 3. Screening (22 November)

Short fine-tunes (`scripts/chain_screen.sh`): 400 updates, seeds 42 and 43.
- Base: the best policy D1 s43/700 (`D_takeoff_prior.md` §6).
- Base flags: speed up to 2.0 m/s, `--success_bootstrap`, `--cmd_range 0.4 0.8`, `--alive_cmd_ref 0.8`.

| arm | added flags |
|---|---|
| S0 control | none |
| S1 gap terms | `--gap_foot -2.0 --gap_land_bonus 2.0 --gap_height 1.0 0.30` |
| S2 deeper fade | `--cpg_fade 0.5 --cpg_fade_sched 0 300` |
| S3 both | S1 + S2 |

Evaluation:
- seeds 30000+, checkpoints at updates 200 and 399 plus the base;
- gaps at levels 0/2–9 and hurdles, steps and flat at levels 0/3/6/9, 20 episodes per cell;
- route suite 16 courses × 20 episodes.

Results: `logs/terrain_validation/S_gap`, `S_hs`; `logs/waypoint_v2_validation/S_route`.

## 4. Results

Per checkpoint (gap success per level; hurdle and step overall and at L9):

| policy | gap L0 | L3 | L5 | L6 | L7 | L8 | L9 | gap all | hurdle | step | hurdle L9 | step L9 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base D1 s43/700 | 0.80 | 0.60 | 0.20 | 0.15 | 0.15 | 0.00 | 0.00 | 0.35 | **0.91** | **0.99** | **0.80** | **0.95** |
| S0 s42/200 | 0.65 | 0.65 | 0.35 | 0.40 | 0.05 | 0.15 | 0.10 | 0.39 | 0.89 | 0.90 | 0.60 | 0.75 |
| S0 s42/399 | 0.70 | 0.65 | 0.45 | 0.35 | 0.25 | 0.15 | 0.15 | 0.41 | 0.96 | 0.81 | 0.85 | 0.70 |
| S0 s43/200 | 0.40 | 0.20 | 0.40 | 0.20 | 0.25 | 0.15 | 0.10 | 0.30 | 0.69 | 0.85 | 0.20 | 0.65 |
| S0 s43/399 | 0.50 | 0.55 | 0.30 | 0.30 | 0.15 | 0.25 | 0.15 | 0.34 | 0.88 | 0.86 | 0.70 | 0.80 |
| S1 s42/200 | 0.65 | 0.30 | 0.50 | 0.30 | 0.30 | 0.10 | **0.35** | 0.37 | 0.72 | 0.84 | 0.35 | 0.70 |
| **S1 s42/399** | 0.80 | 0.60 | 0.45 | 0.40 | 0.30 | 0.15 | 0.05 | **0.44** | 0.90 | 0.95 | 0.65 | 0.80 |
| S1 s43/200 | 0.75 | 0.55 | 0.45 | 0.45 | 0.20 | 0.05 | 0.05 | 0.39 | 0.88 | 0.82 | 0.60 | 0.60 |
| S1 s43/399 | 0.55 | 0.35 | 0.20 | 0.15 | 0.15 | 0.00 | 0.00 | 0.24 | 0.91 | 0.84 | 0.75 | 0.65 |
| S2 s42/399 | 0.70 | 0.00 | 0.15 | 0.00 | 0.00 | 0.00 | 0.00 | 0.12 | 0.45 | 0.60 | 0.10 | 0.05 |
| S2 s43/399 | 0.10 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.68 | 0.71 | 0.05 | 0.55 |
| S3 s42/399 | 0.75 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.08 | 0.53 | 0.54 | 0.05 | 0.15 |
| S3 s43/399 | 0.35 | 0.15 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.07 | 0.38 | 0.74 | 0.20 | 0.10 |

Arm means (both seeds, both checkpoints): gap all S0 0.36, **S1 0.36**, S2 0.18, S3 0.16. Gap L7–9: S0 0.15, S1 0.15, base 0.05. The route suite is 0.99–1.00 for every checkpoint.

## 5. Problems and findings

1. **The gap terms give no clear gain in 400 updates.** S1 has the single best gap checkpoint (s42/399, 0.44), but its seed-43 final is the worst S0/S1 checkpoint (0.24). Arm means are tied with the control (0.36). With 180 gap episodes per checkpoint the noise is about ±0.04.
2. **The height reward was effectively off.** Its threshold (base height 0.30 m over the gap) is above the policy's typical peak (0.29 m); in training it averaged about 1e-6 per step. Only the foot penalty and the landing bonus were tested. Fix for any next run: `--gap_height 1.0 0.27`.
3. **Continued training alone starts to solve wide gaps.** The base scored 0 at 36–40 cm; after 400 more updates S0 and S1 reach 0.05–0.35 there. The training curriculum moves to wider gaps (training gap level about 7 at the end), and the policy follows. This is the strongest argument for a longer run.
4. **A deeper gait-generator fade (0.5) breaks the policy again** by update 399, on every obstacle type (also confirmed in segment E with 0.6). 0.3 is the ceiling at this budget.
5. **Hurdles and steps dip slightly** in every fine-tune (about 0.86 against 0.91–0.99 for the base): the training time spent on gaps costs a little elsewhere.

## 6. Recommendation for a long run

Base D1 s43/700:
- continued training with the S1 gap terms and the height threshold lowered to 0.27 m;
- no deeper fade;
- the adaptive curriculum (segment G) to keep gap levels honest;
- two seeds of about 3–4 h each, checkpoints every 250 updates, selection over the whole run;
- hurdle and step L9 at a fixed 1.2 m/s added to the evaluation.

## 7. Skill switch: BEST on walking, hurdles and steps, WIDE on wide gaps (22 November)

**Motivation.** In the viewer and the evaluation, the screening checkpoint S1 s42/200 ("WIDE") crosses wide gaps at speed far better than the best policy D1 s43/700 ("BEST"), but is worse on hurdles, steps and narrow gaps.

**Code** (commits `34e34ff`, `e2930da`; `a1_parkour_mujoco/switch_policy.py`, tests `test_switch_policy.py`):
- A `.switch.json` file names a `default` and a `gap` checkpoint, plus an optional `gap_min_size` [m].
- At every step the gap policy acts when the jump flag of the obstacle-skill input is set (from 0.6 m before the near lip to the landing point) and the obstacle size is at least `gap_min_size`. Otherwise the default acts.
- The evaluators and the viewer accept a switch file wherever they take a checkpoint. Normal checkpoints replay unchanged.
- Files: `logs/a1_SW_best_wide/spec/best_wide.switch.json` (all gaps) and `logs/a1_SW_best_wide20/spec/best_wide20.switch.json` (gaps of 20 cm and up).

**Confirmation** (seeds 40000+, 40 episodes per cell). Results are in `logs/terrain_validation/WIDE_confirm*`, `SW_confirm*`, `SW20_confirm*` and `logs/waypoint_v2_validation/SW_flat_check`. Gap success:

| commands, gap levels | BEST | WIDE | switch, all gaps | **switch, ≥ 20 cm** |
|---|---|---|---|---|
| 0.5–0.8, L0 / 3 / 6 / 9 | 0.95 / 0.65 / 0.35 / 0.00 | 0.70 / 0.53 / 0.50 / 0.07 | 0.42 / 0.53 / 0.35 / 0.20 | **0.95 / 0.65 / 0.35 / 0.20** |
| level-tied, L0 / 3 / 6 / 9 | 0.95 / 0.80 / 0.38 / 0.12 | 0.70 / 0.65 / 0.68 / 0.42 | 0.42 / 0.70 / 0.65 / 0.30 | **0.95 / 0.80 / 0.65 / 0.30** |
| fixed 1.6 m/s, L6 / 7 / 8 / 9 | 0.68 / 0.40 / 0.23 / 0.20 | 0.72 / 0.70 / 0.62 / 0.33 | 0.72 / 0.82 / 0.55 / 0.42 | **0.72 / 0.82 / 0.55 / 0.42** |

Hurdles and steps with the switch are identical to BEST:
- at 0.5–0.8 m/s, levels 0/3/6/9: hurdle 1.00 / 1.00 / 0.93 / 0.78, step 1.00 / 0.97 / 0.97 / 0.90;
- at 1.6 m/s, levels 6–9: hurdle 0.95 / 0.80 / 0.82 / 0.78, step 1.00 / 0.97 / 0.88 / 0.85.

WIDE is worse there: at 0.5–0.8 m/s hurdle L9 0.33 and step L9 0.78. The flat route suite is 1.00.

**Findings.**
1. **The switch with a 20 cm threshold is the best overall policy.** It has BEST's narrow-gap, hurdle, step and route performance, and WIDE-level or better wide-gap performance at speed (32 cm at 1.6 m/s: 0.82 against 0.70 for WIDE and 0.40 for BEST).
2. **Switching on narrow gaps hurts.** The switch without a threshold scores 0.42 at 5 cm, below both of its parts: a policy change 0.6 m before a small gap disturbs the stride. The size threshold removes this.
3. **WIDE alone is still better in two cells:** 28 cm at slow commands (0.50 against 0.35) and 40 cm at level-tied commands (0.42 against 0.30). A single distilled student trained on both teachers could recover these.
4. **Hind-leg hits on the far lip** (seen in the viewer): on gaps WIDE averages 5.6–6.0 riser hits per episode against 3.8–4.4 for BEST. Its leap gets across but the trailing hind foot scrapes the lip, which yaws the robot. Candidate fixes for a next run:
   - the F height reward with a reachable threshold (`--gap_height 1.0 0.27`; at 0.30 it never fired);
   - `--hind_clearance` extended to the far-lip region.

**Next options:**
- distil the switch into one network (teacher–student, also the first step toward a camera student);
- a long RL run from BEST with the corrected gap terms;
- watch the switch in the viewer (see below).

```bash
SW=logs/a1_SW_best_wide20/spec/best_wide20.switch.json
python scripts/viz_height_scan.py --course gap --level 7 --checkpoint $SW --cmd_vel 1.6
python scripts/viz_height_scan.py --course hurdle --level 9 --checkpoint $SW --cmd_vel 0.8
```


## 8. Distilling the switch into one network (23 November)

**Code:** `distill.py` (DAgger). The student has the teachers' architecture and starts from BEST. Each update: 24 steps in 256 environments with the teacher's action executed with probability β (linear to 0), every visited observation labelled with the switch's action, then minibatch regression on a 400k-sample FIFO buffer. Options: `--gap_weight` (loss weight in gap zones), `--weight_all_gaps`, `--uniform_levels` (new `terrain.uniform_levels`: every episode draws its level uniformly from 0–9; off by default). Checkpoints have the usual format.

**Runs and confirmation** (seeds 40000+, 40 episodes per cell), gap success at 0.5–0.8 m/s, L0/3/6/9 (switch: 0.95/0.65/0.35/0.20):

| run | change | best checkpoint | gap | flat route |
|---|---|---|---|---|
| DS (1000 updates) | gap weight 3 where the gap teacher acts | 1000 | 0.62/0.53/0.40/0.12 | 1.00 |
| DS2 (from DS/1000) | weight on all gap-zone states | 1000 | 0.55/0.53/0.35/0.12 | 1.00 |
| DS3 (from DS/1000) | uniform levels | 500 | 0.82/0.72/0.38/0.15 | 1.00 |

**Diagnosis** (40 gap-L0 episodes, student driving): before the gap the student matches the switch (action MSE 0.0001); in the gap zone it matches WIDE (MSE 0.01–0.02) instead of BEST (0.07–0.11), on a 5 cm gap where the switch uses BEST. Cause: the terrain curriculum starts at level 4 and promotes, so narrow gaps are almost absent from the data, and the student learns "gap zone → WIDE" without using the size input. Uniform levels raise gap L0 from 0.62 to 0.82, still below 0.95.

**Outcome:** not adopted. The long RL run with adaptive levels (`G_adaptive_curriculum.md` §3–5) gives a single network that beats the switch overall.
