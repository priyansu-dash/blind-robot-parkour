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

## 3. Training (23 November)

**Long runs** (`scripts/chain_overnight.sh BASE`): two fine-tunes of BEST (D1 s43/700), 3 hours each (about 8,000 updates), one after the other. Both use the segment B speed flags and the F gap terms with a reachable height threshold (`--gap_foot -2.0 --gap_land_bonus 2.0 --gap_height 1.0 0.27`).

| run | extra flags | seed |
|---|---|---|
| O1_gap27 | (none: per-environment curriculum) | 42 |
| O2_gap27_adapt | `--adaptive_levels 0.65 0.3 20 10` | 43 |

**Hind-leg scrape fix** (`scripts/chain_hind.sh`): at 1.6 m/s on level 6–9 hurdles and steps, O2's trailing hind leg touches the obstacle 4–5 times per episode, and some of these touches end in a fall. The stumble penalty was weak (−1) and only counted contacts with horizontal force above 4 × vertical. New `train.py --feet_stumble W RATIO` sets both. Two 1.5-hour fine-tunes of O2/8000, same flags as O2, terrain weights 0.1/0.325/0.325/0.25 (gap share unchanged), starting level 6, seed 43:

| run | extra flags |
|---|---|
| H1_stumble | `--feet_stumble -5.0 1.5` |
| H2_stumble_clear | `--feet_stumble -5.0 1.5 --hind_clearance 2.5` |

## 4. Results

Selection: seeds 30000+, every 1000th (O) or 500th (H) checkpoint. Confirmation: seeds 40000+, 40 episodes per cell; levels 0/3/6/9 at 0.5–0.8 m/s and with level-tied commands, levels 6–9 at a fixed 1.6 m/s; flat route suite. Directories: `logs/terrain_validation/O_select*`, `O2_confirm*`, `H_select*`, `Hfix_confirm*`, `logs/waypoint_v2_validation/O2_flat_check`, `Hfix_flat_check`.

**Selection (O runs, 0.5–0.8 m/s, mean obstacle success):** BEST 0.733; O1 best checkpoint 0.828 (8000), most O1 checkpoints below BEST; O2 0.78–0.92, best 6000 (0.922) and 8000 (0.911).

**Confirmation:**

| | switch | O2/8000 | H1/3000 | **H2/2500** | H2/3500 |
|---|---|---|---|---|---|
| obstacle, 0.5–0.8 | ≈ 0.80 | 0.904 | 0.879 | **0.950** | 0.883 |
| obstacle, level-tied | – | 0.902 | 0.896 | **0.975** | 0.933 |
| obstacle, 1.6 m/s L6–9 | – | 0.917 | 0.915 | **0.952** | 0.935 |
| gap L0/3/6/9, 0.5–0.8 | 0.95/0.65/0.35/0.20 | 0.93/0.80/0.85/0.45 | 0.85/0.82/0.68/0.62 | **1.00/0.88/0.85/0.78** | 0.93/0.78/0.55/0.57 |
| gap L6–9, 1.6 m/s | 0.72/0.82/0.55/0.42 | 0.90/0.93/0.95/0.78 | 1.00/0.95/0.97/0.97 | 0.97/0.95/0.93/0.90 | 0.93/0.93/0.82/0.88 |
| hurdle+step riser hits, 0.5–0.8 / 1.6 | – | 3.18 / 4.58 | 2.29 / 3.08 | 2.28 / 3.92 | 2.77 / 3.74 |
| hurdle+step falls, 1.6 | – | 0.028 | 0.059 | **0.016** | 0.013 |
| route suite | 1.00 | 0.98 | 1.00 | **1.00** | 1.00 |

O2/6000 (not in the table): obstacle 0.900, gaps 1.00/0.95/0.93/0.55, route 1.00, weaker hurdles and steps at 1.6 m/s.

**Best policy: `logs/a1_H2_stumble_clear/20261123_150152/ckpt_002500.pt`** (one network, no switch). Hurdle and step level 9 at 0.5–0.8 m/s: 0.97 / 0.97.

## 5. Problems and fixes

1. **Adaptive level windows are the main gain.** O1 (same gap terms, old curriculum) stays near or below BEST for most of the run; O2 doubles gap success and also improves hurdles and steps. The window keeps every environment training near its type's frontier, while the per-environment rule lets levels drift and spend episodes on solved or unsolvable cells.
2. **The O2 policy is faster, not higher.** Approach speed at hurdle L6 rises from 0.78 to about 1.1 m/s; the peak base height over the obstacle stays at about 0.21 m. Obstacles are crossed with long, fast strides, not a ballistic jump.
3. **Hind-leg scrapes at speed.** Fixed in part by the stronger stumble penalty with a lower force ratio, plus a stronger hind-clearance reward (H2). Contacts drop by 15–30 %, falls by about 40 %, and gaps improve as well, but 2–4 contacts per episode remain on levels 6–9.
4. **Selection noise.** H1/3000 led the 1.6 m/s selection (20 episodes per cell) but was the weakest H checkpoint in confirmation; H2/2500 was the most consistent. Confirmation on 40 episodes per cell was needed to pick.
