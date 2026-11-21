# Segment G: adaptive per-type level windows

**Status:** code written and tested (commit `430c2c2`, merged); training follows segment F.

## 1. Goal

The terrain curriculum so far is the legged_gym rule, applied per environment at each reset:
- level up when the base passed the landing point;
- level down when it never reached the obstacle;
- (segment C) gap demotion when it reached the gap but did not land beyond it.

Each environment's level does a random walk, so the levels in training spread widely. The 256-environment runs show training levels settling around hurdle and step 7 and gap 4, with cross rates near 0.6. Levels 8–9 are rarely trained on.

Plan §19 Phase-5.9 proposes DORAEMON (Tiboni et al., ICLR 2024): widen the training distribution only while success stays above a threshold, with a trust region on each change. Segment G implements a simplified version.

## 2. Code (commit `430c2c2`)

`--adaptive_levels UP DOWN MIN_N COOLDOWN` (e.g. `0.65 0.3 20 10`):
- **Runner** (`runner.AdaptiveLevels`): for each obstacle type it keeps a **top level**, starting at `--terrain_initial_level`. It records the crossing result of every finished episode played at the top level. After each update:
  - the top level rises by one when the cross rate of these episodes is ≥ UP;
  - it drops by one when the rate is < DOWN;
  - a decision needs at least MIN_N episodes and at least COOLDOWN updates since the type's last change (trust region);
  - the counts restart after each change.
- **Environment** (`terrain.sample_window_level`): a new obstacle episode draws its level from a window under the top level:
  - 40 %: exactly the top level (the level being tested);
  - 35 %: one of the two levels below it;
  - 25 %: uniform over 0 … top (keeps the easy levels in the mix against forgetting).
- The tops reach the worker processes through `set_runtime(lvl_top_<type>=...)`. They are logged as `terrain_<type>_top`, and are saved in and restored from checkpoints.
- Evaluation fixes the level (`fixed_level`), so this has no effect there. Without runtime values, the old per-environment rule applies unchanged (tested: same types and levels on the same seed).

Tests (`TestAdaptiveLevels`):
- the window distribution;
- the promote, demote, minimum-count and cooldown rule;
- state save and load;
- the environment uses the tops;
- the old rule applies without runtime values.

## 3. Training

(filled in after the run)

## 4. Results

(filled in after the run)

## 5. Problems and fixes

(filled in after the run)
