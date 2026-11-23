# Phase 5+: from crossing to jumping (segments A–H)

Phase 5 ended with a policy that crosses hurdles and steps up to about level 6 by stepping over them, but never jumps, and gaps fail. The plan in `documentation/phase5_handoff.md` §19 was reordered after the Phase-5.1 measurements (§22) into eight segments, run in order. Each segment warm-starts from the previous winner.

| segment | content | file |
|---|---|---|
| A | privileged critic, 256-environment baseline | [A_privileged_critic.md](A_privileged_critic.md) |
| B | run-up speed: level-tied commands, sprint episodes, speed gate | [B_run_up_speed.md](B_run_up_speed.md) |
| C | edge penalty, obstacle-zone relief and energy, gap demotion | [C_edge_zone.md](C_edge_zone.md) |
| D | take-off prior with a scheduled fade | [D_takeoff_prior.md](D_takeoff_prior.md) |
| E | gait-generator fade near obstacles | [E_cpg_fade.md](E_cpg_fade.md) |
| F | gaps: foot-in-trench penalty, landing bonus, height reward | [F_gaps.md](F_gaps.md) |
| G | adaptive per-type level windows | [G_adaptive_curriculum.md](G_adaptive_curriculum.md) |
| H | final gate on the reserved seeds | [H_gate.md](H_gate.md) |

## Status (23 November)

| segment | state |
|---|---|
| A | done: privileged critic, winner A1 s42/400 |
| B | B5 fix (`--success_bootstrap`) removes most of the slow-command stall (route 0.17–0.61 → 0.72–0.91), still below 0.95; best obstacle policy B5 s42/750 (level-tied 0.710) |
| C | trained with B5: no reliable gain over B5; C3 (gap demotion) best single checkpoint, C1 worse |
| B (slow commands) | `--cmd_range 0.4 0.8` + `--alive_cmd_ref 0.8` (F3 fine-tune): route suite 1.00 on the 40000+ seeds |
| D | trained: the prior does not help at the arm level; best single checkpoint D1 s43/700 (obstacle 0.792, route 1.00) |
| E | a fade of 0.6 collapses; 0.3 (E2) trains and is the best arm by a small margin |
| F | screened: gap terms tied with plain continued training in 400 updates; continued training starts to solve wide gaps (L7–9 up to 0.35); fade 0.5 breaks the policy |
| skill switch | BEST (walking, hurdles, steps, narrow gaps) + WIDE (gaps ≥ 20 cm): best overall; gap at 1.6 m/s L7 0.82, L9 0.42; hurdles/steps = BEST; route 1.00 (`F_gaps.md` §7) |
| G | trained (23 Nov): 3-hour run with adaptive level windows + gap terms (O2) beats the switch; hind-leg scrape fix (H2, `--feet_stumble -5 1.5 --hind_clearance 2.5`) = **best policy `logs/a1_H2_stumble_clear/20261123_150152/ckpt_002500.pt`**: obstacle 0.950 (0.5–0.8 m/s), 0.952 at 1.6 m/s, route 1.00 (`G_adaptive_curriculum.md` §3–5) |
| hind-leg fix 2 | whole-hind-leg contact penalty + gap anchor (`--hind_contact`, `--gap_anchor`): **final policy `logs/a1_K1_hind5/20261123_173024/ckpt_001000.pt`** (fewer contacts and falls at 1.6 m/s, gaps unchanged; `G_adaptive_curriculum.md` §6) |
| distillation | DAgger student of the switch (`distill.py`): narrow gaps 0.82 vs 0.95, not adopted (`F_gaps.md` §8) |
| H | **done**: final gate on seeds 50000+ with K1/1000: obstacle 0.938, L6–9 0.96, route 1.00 at 0.5–0.8 m/s; 0.971 at 1.6 m/s (`H_gate.md`) |

## Protocol (same for every segment)

- Every change is an opt-in `train.py` flag. Old checkpoints replay bit-identically with the flags off.
- Two seeds per arm (42, 43), 800 updates, 256 environments over 24 worker processes, about 17 min per run.
- **Selection:** seeds 30000+, every 50th checkpoint, levels 0/3/5/6/8/9, 10 episodes per cell (`scripts/select.sh`).
- **Confirmation:** seeds 40000+, levels 0–9, 40 episodes per cell, plus the flat route suite (16 courses × 40 episodes). Both at 0.5–0.8 m/s, the specification the Phase 3 gate passed under.
- **Final gate:** seeds 50000+, once, in segment H.
- **Columns** (`scripts/summarize.py`):
  - obstacle = mean success over hurdle, step and gap;
  - L6–9 = mean success over hurdle and step levels 6–9;
  - route = flat route suite completion;
  - v_app / peak / flight H6 = approach speed, peak base height over the obstacle top, and the share of episodes with all four feet airborne, at hurdle L6.

## Scripts

| script | use |
|---|---|
| `scripts/train_<seg>.sh` | the training queue of a segment, one run after another (`nohup`, log in `logs/queue/`) |
| `scripts/select.sh SEG GLOB` | waits for the segment's training to finish, then runs selection |
| `scripts/summarize.py` | comparison tables from `eval_terrain.py` and `eval_waypoint_iter2.py` outputs |
| `scripts/gate_H.sh CKPT` | final gate |
| `scripts/chain_overnight.sh BASE` | two 3-hour fine-tunes (O1, O2) and selection |
| `scripts/chain_hind2.sh` | whole-hind-leg penalty with gap anchor (K1, K2) and selection |
| `scripts/chain_hind.sh` | hind-leg scrape fine-tunes (H1, H2) and selection |
| `../distill.py` | distil a `.switch.json` into one network (DAgger) |
