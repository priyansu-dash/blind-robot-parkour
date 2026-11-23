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

## 6. Whole-hind-leg contact penalty with a gap anchor (23 November, evening)

**Diagnosis** (H2/2500, 1.6 m/s, hurdle and step L6–9, 20 episodes per cell, every leg–face contact logged): hind legs make 7.7–7.8 face contacts per episode on both hurdles and steps, front legs 4.7 (hurdle) and 0.8 (step). Most hind contacts are the **calf (3.8–3.9 per episode) and thigh (1.0–2.1)**, at about 65–75 % of the obstacle height, while the foot is already 0.12–0.26 m above the ground. The foot-height clearance reward is met; the shin and knee, which trail behind the foot, hit the face. Each contact costs 0.3–0.5 m/s for a moment.

**Code** (all off by default; old checkpoints replay bit-identically, 60/60 episodes):
- `--hind_contact W`: per second, W × number of hind thigh/calf/foot geoms touching a near-vertical terrain face (|n_z| < 0.5), on hurdles and steps only (`terrain.hind_contact`, `hind_contact_types`).
- `--gap_anchor CKPT COEF`: PPO loss term COEF × ‖μ − μ_ref‖² on states with the gap skill flag set (`ppo.anchor_checkpoint`, `anchor_coef`). Gap behaviour stays close to the reference while hurdles and steps change.
- Tests: `test_hind_anchor.py`.

**Runs** (`scripts/chain_hind2.sh`): fine-tunes of H2/2500 with its flags, gap anchor H2/2500 with coefficient 1.0, gap share 25 %, 1.5 h each: K1 `--hind_contact -5`, K2 `--hind_contact -15`.

**Confirmation** (seeds 40000+, 40 episodes per cell):

| | H2/2500 | **K1/1000** | K1/2000 |
|---|---|---|---|
| 1.6 m/s: obstacle / hits / falls | 0.952 / 3.92 / 0.016 | 0.948 / **3.23 / 0.009** | 0.915 / 3.00 / 0.044 |
| 1.6 m/s gap L6–9 | 0.97/0.95/0.93/0.90 | 0.93/0.97/0.97/0.85 | 0.97/0.95/0.95/0.80 |
| 0.5–0.8: obstacle / hits | 0.950 / 2.28 | **0.958** / 2.68 | 0.950 / 2.45 |
| 0.5–0.8 gap L0/3/6/9 | 1.00/0.88/0.85/0.78 | 1.00/0.97/0.88/0.85 | 0.90/0.93/0.90/0.80 |
| level-tied obstacle | 0.975 | 0.960 | 0.956 |
| route suite | 1.00 | 1.00 | 1.00 |

K2 (−15) gave no checkpoint better than H2 in selection (hits 2.6–3.9 at 1.6 m/s).

**Findings.**
1. The gap anchor holds gap performance in every setting.
2. The contact penalty has a small effect: K1/1000 has about 18 % fewer hurdle/step contacts and fewer falls at 1.6 m/s, and slightly more light contacts at 0.5–0.8 m/s. A stronger weight did not help; the contacts did not fall during training. The remaining contacts come from the hind-leg geometry at speed and likely need a different hind swing or a real jump.
3. **Final policy: K1/1000** (`logs/a1_K1_hind5/20261123_173024/ckpt_001000.pt`). In the viewer it crosses hurdles and steps at 1.6 m/s without the visible stumble, with the same gap performance as H2/2500.
