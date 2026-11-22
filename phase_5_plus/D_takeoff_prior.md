# Segment D: take-off prior with a scheduled fade

**Status:** trained 22 November together with E (D/E queue). Result: the prior does not help; after it fades out the policy is no better than the control.

## 1. Goal and code

The policy steps over obstacles and never leaves the ground with all four feet (peak base height over the obstacle 0.17–0.20 m in every segment so far). PPO rarely discovers a jump on its own with about 5 M samples per run. Segment D shows the motion instead:
- a scripted crouch-and-push added to the joint targets once per obstacle episode, when the front feet come within LEAD m of the first edge;
- the hind legs start HIND_DELAY s later;
- its weight is 1 until update START, then a cosine fade to exactly 0 at END. `train.py` refuses END ≥ `--max_iter`, so the final policy never depends on the prior.

| flag | effect |
|---|---|
| `--takeoff_prior LEAD DUR HIND_DELAY CROUCH PUSH_F PUSH_H HIP` | the motion (crouch for 40 % of DUR, then push) |
| `--prior_fade START END` | weight schedule |
| `--prior_types hurdle gap` | obstacle types it acts on |

- The weight and the motion phase are critic inputs [23] and [24].
- Checkpoints store the weight in effect, and evaluators replay it (`--prior_weight 0` scores without the prior).
- Tests: `test_takeoff_prior.py`. Old checkpoints replay bit-identically (400 reference episodes).

## 2. Open-loop search (20 November)

`search_takeoff.py` on the then-best policy (64 parameter sets, command 1.0, seeds 30000+): no set beat the no-prior policy beyond the noise. Stronger pushes raised the peak base height (0.23 → 0.29 m) but lowered success, almost entirely on steps (step L6 0.63 → about 0.3). On hurdles and gaps the mild prior was about neutral, so training restricts it to those two types (`run_guide.md` §8.5).

Before training, the search is re-run on the segment-C winner.

## 3. Training (22 November)

- Base: F3 s43/299 (speed up to 2.0 m/s, `--success_bootstrap`, `--cmd_range 0.4 0.8`, `--alive_cmd_ref 0.8`).
- D/E queue (`scripts/chain_FDE.sh`, `chain_DE_rest.sh`), 800 updates, seeds 42 and 43:
  - control: the base flags only;
  - **D1:** `--takeoff_prior 0.15 0.3 0.1 0.2 0.4 0.4 0.3 --prior_fade 300 600 --prior_types hurdle gap`. The weight is 1 until update 300 and 0 from 600, so only checkpoints from 600 on are prior-free;
  - E1, E2 and D+E: see `E_cpg_fade.md`.
- The take-off search was not re-run on the new base. The open-loop search had not predicted training value, so the planned mild setting was used.

## 4. Results

**Selection** (seeds 30000+, every 50th checkpoint, levels 0/3/5/6/8/9, 10 episodes per cell). Mean obstacle success per run:

| arm | 0.5–0.8 m/s: s42 / s43 | level-tied: s42 / s43 |
|---|---|---|
| control | 0.677 / 0.657 | 0.685 / 0.671 |
| D1 prior | 0.626 / 0.661 | 0.656 / 0.649 |

On the prior-free checkpoints (update 600 on), as means over checkpoints at 0.5–0.8 m/s:

| arm | hurdle | step | gap | peak over the obstacle, L6+ [m] | longest flight, L6+ [s] |
|---|---|---|---|---|---|
| control | 0.771 | 0.893 | 0.336 | 0.207 | 0.048 |
| D1 | 0.798 | 0.879 | 0.287 | 0.201 | 0.055 |

The prior left no lasting jump: the peak height and the flight time are unchanged once it has faded out. It does not raise success over the control either.

## 5. Problems

- **No transfer of the motion.** While active, the prior adds a crouch-and-push, but the policy does not keep it after the fade. This matches the open-loop search, where the prior gave no gain on the policy it was added to, and the xterra note that policies drop the prior's own pattern.
- **Combined with the generator fade (D+E),** the prior did not prevent the collapse (see `E_cpg_fade.md`).

Kept for later: a gap-specific prior (larger push, hind legs timed to the far lip) combined with F's gap rewards, so that the motion is also rewarded after the prior fades. Confirmation numbers: section 6.

## 6. Confirmation of segments D and E (22 November)

Seeds 40000+, levels 0/3/6/9, 40 episodes per cell; route suite 16 courses × 40 episodes. Results: `logs/terrain_validation/DE_confirm*`, `logs/waypoint_v2_validation/DE_flat_check`.

| policy | hurdle | step | gap | obstacle (0.5–0.8) | L6–9 | obstacle (level-tied) | approach speed H6 (level-tied) | route |
|---|---|---|---|---|---|---|---|---|
| A winner (for reference) | 0.72 | 0.78 | 0.23 | 0.575 | 0.58 | – | – | 0.98 |
| B5 s42/750 | 0.78 | 0.89 | 0.22 | 0.629 | 0.74 | 0.710 | 0.88 | 0.91 |
| F3 s43/299 (the D/E base) | 0.91 | 0.91 | 0.43 | 0.748 | 0.82 | 0.704 | 1.15 | **1.00** |
| control s42/350 | 0.89 | 0.95 | 0.47 | 0.771 | 0.85 | 0.729 | 1.25 | **1.00** |
| control s42/500 | 0.93 | 0.95 | 0.46 | 0.779 | **0.90** | 0.735 | 1.20 | **1.00** |
| E2 s43/400 | 0.89 | 0.92 | 0.42 | 0.746 | 0.82 | 0.752 | 1.25 | **1.00** |
| E2 s43/450 | 0.88 | 0.90 | 0.47 | 0.750 | 0.78 | 0.735 | 1.32 | **1.00** |
| E2 s43/550 | 0.81 | 0.81 | 0.33 | 0.652 | 0.68 | 0.717 | 1.15 | 0.98 |
| **D1 s43/700** (prior-free) | **0.93** | **0.96** | **0.49** | **0.792** | 0.89 | **0.804** | 1.22 | **1.00** |

**Findings.**
1. **The slow-command problem is solved.** The F3 base and every D/E candidate complete the route suite at 1.00 on the 40000+ seeds, with no timeouts (B5: 0.91).
2. **New best policy: D1 s43/700**, `logs/a1_D1_prior_s43/20261122_155650/ckpt_000700.pt`.
   - Obstacle success 0.792 at the specification commands (A winner 0.575), and 0.804 at its level-tied commands.
   - Hurdle and step levels 6–9 at 0.89; gap 0.49; route suite 1.00.
   - Its lead over the control checkpoint s42/500 (0.779) is within selection noise. At the arm level the prior was worse than the control (selection: 0.626 against 0.657 on the worse seed), so the gain comes from the slow-command fixes and the continued speed training, not from the prior.
3. **Hurdles and steps: no jump** (peak over the obstacle 0.18–0.21 m for every policy). **Gaps: an emergent small leap.** On gaps, the best policy (D1 s43/700) leaves the ground with all four feet more often the wider the gap:

   | gap | success (0.5–0.8 / level-tied) | episodes with flight ≥ 0.08 s | longest flight |
   |---|---|---|---|
   | L0, 5 cm | 38/40 / 38/40 | 0 % | 0.04 s |
   | L3, 16 cm | 26/40 / 32/40 | 10–12 % | 0.14 s |
   | L6, 28 cm | 14/40 / 15/40 | 25–28 % | 0.20 s |
   | L9, 40 cm | 0/40 / 5/40 | 33–40 % | 0.18 s |

   Episodes with a flight of at least 0.08 s, gap L3 / L6 / L9: F3 base 0.05 / 0.23 / 0.12; control s42/500 0.05 / 0.20 / 0.17; E2 s43/450 0.00 / 0.12 / 0.23; **D1 s43/700 0.10 / 0.25 / 0.40**.
   - The small hop at 28 cm predates the prior: the base and the control show it too.
   - D1 s43/700 hops clearly more at the widest gap (40 % against 12–23 %). The prior may have left a lasting effect on gaps (the prior acts on hurdles and gaps), but that is one checkpoint and not confirmed.

   The leap is not reliable yet: about 37 % success at 28 cm, with failures at the take-off point and hind-foot placement. The 5/40 at 40 cm with level-tied commands are the first successes on the widest gap. (The means over all obstacle types used earlier hid this.)
4. **Gaps:** 0.42–0.49 at the specification commands, mostly limited by foot placement (feet dropping into the trench), which is what segment F targets.
