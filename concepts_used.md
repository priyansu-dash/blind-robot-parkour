# Concepts used in Phase 5 and segments A–H

A reference for explaining the project: what each technique is, why it was tried, how it was built here, and what it did. Numbers are deterministic success rates (40 episodes per cell unless stated) on the A1 quadruped in MuJoCo, trained with PPO.

**Task.** The robot follows a speed command (0.5–0.8 m/s in the specification) along a course with one obstacle: a hurdle (3–20 cm high), a step up (2–20 cm) or a gap (5–40 cm wide), at difficulty levels 0–9. "Success" means all three course goals are reached.

**Final result** (reserved seeds 50000+, run once): obstacle success 0.938 (Phase 5 start: 0.473), hurdle and step levels 6–9 0.96 (start: 0.34), flat route suite 1.00, and 0.971 at 1.6 m/s on levels 6–9.

---

## 1. Foundations (Phase 5 base, 11–14 November)

### 1.1 Residual RL on a central pattern generator (CPG)
- **What:** a CPG produces a rhythmic trotting pattern of joint targets. The neural network does not output joint targets from scratch; it outputs a *residual* (a correction) added to the CPG pattern.
- **Why:** learning a gait from zero is slow and often produces unnatural motion. Starting from a working gait lets RL spend its effort on terrain adaptation.
- **Here:** PPO (actor–critic, MLP 512-256-128) trains the residual; the CPG runs at 3 Hz.
- **Interview angle:** this is a form of *structured prior*: the controller is a known-good baseline plus a learned correction. The trade-off is that the prior can limit behaviours far from it, which is one reason the robot strides over obstacles instead of jumping.

### 1.2 Height scan (exteroception)
- **What:** a grid of terrain heights ahead of and around the robot, given to the policy as extra inputs.
- **Why:** without it the policy is blind and can only react after touching an obstacle.
- **Here:** `a1_parkour_mujoco/height_scan.py`. The network was widened with zero-initialised input columns, so the parent policy's behaviour was reproduced exactly before training on terrain (a *function-preserving* network expansion).

### 1.3 Terrain curriculum
- **What:** training starts on easy obstacles and moves to harder ones as the policy succeeds.
- **Here:** each environment keeps a level per obstacle type: promote after a crossing, demote after failing well before the obstacle.
- **Problem found later:** levels random-walk, so training spends time on levels that are already solved or still impossible (see 2.9).

### 1.4 Simulator contact fix
- **What:** MuJoCo's static collision acceleration structure ("midphase") went stale when obstacle boxes were moved between episodes, so some contacts were missed. It was turned off, and a gap under the runway was closed.
- **Why it matters:** every result before the fix was measured in a slightly wrong simulator and had to be re-measured. A lesson in validating the simulator before trusting learning results.

### 1.5 Terrain-aware swing (`--swing_boost`, `--swing_per_leg`)
- **What:** the CPG raises each foot's swing height when the height scan shows an edge just ahead; the per-leg version lifts each foot when that foot approaches the edge.
- **Result:** pooled hurdle crossing rose from 0.10 (Phase 4 parent) to 0.31 with the swing alone and no retraining, and to 0.48 after terrain training with it (first Phase 5 gate). A cheap, hand-designed prior that gave a large gain.

### 1.6 Posture, stumble and clearance rewards
- **What:** reward shaping terms:
  - stumble penalty: a foot or calf pushing sideways on a vertical face;
  - pitch, roll and hip-symmetry penalties that keep the body level;
  - hind-foot clearance reward over the obstacle;
  - a front-leg brace to stop the robot from nose-diving after a hurdle.
- **Why:** early policies crossed obstacles by stumbling or collapsing forward. Shaping steers the policy toward a cleaner crossing.
- **Interview angle:** every shaping term is a guess about *how* to solve the task; the risk is rewarding a proxy instead of the goal (see 3.2, where the foot-clearance reward was met but the shin still hit).

### 1.7 Hind-leg lift (`--rear_lift_scale`)
- **What:** the CPG lifts the hind legs higher than the front legs over obstacles, because hind legs were catching the edges.

### 1.8 Obstacle-skill input (`--skill_obs`)
- **What:** five extra inputs: flags for walk, climb or jump; distance to the edge; obstacle size.
- **Why:** gives the policy an explicit hint about the upcoming skill. Later the same flags were used to switch policies (2.8) and to anchor gap behaviour (3.3).

### 1.9 Action-noise cap (`--std_cap`)
- **What:** an upper bound on the policy's exploration noise, lowered over training.
- **Why:** PPO's learned noise stayed high (about 1.0–1.4), which made training-time success near zero even for good policies.

### 1.10 Tried and rejected
- **Scripted gap jump:** a hard-coded jump motion. It did not generalise and was removed.
- **Specialist policies per obstacle type:** tested because training on all obstacles seemed to hurt. Specialists were not better, which showed that the skills do not interfere.

---

## 2. Segments A–H (20–23 November)

Each segment added one change as an opt-in training flag (with the flag off, old checkpoints replay identically), trained two seeds, then selected and confirmed checkpoints on separate seed sets (section 4).

### 2.1 Privileged (asymmetric) critic — segment A
- **What:** the critic (value function) receives 25 extra values that the actor does not: obstacle type, size and exact edge distances, curriculum level, true body velocity and height, foot contacts, friction, mass offset and motor strength. The actor still uses only sensor-available inputs.
- **Why:** the critic exists only during training, so it can use simulator information. Better value estimates give better advantage estimates, so the policy improves faster. Standard in legged-robot RL ("asymmetric actor–critic").
- **Result:** obstacle success 0.51 → 0.59.

### 2.2 Parallel environments over multiple processes
- **What:** 256 robots simulated on 24 worker processes, so one PPO update takes about 3 s.
- **Why:** on-policy RL needs a lot of fresh experience; more environments give lower-variance updates. This was an engineering step, not an algorithm change, but every later result depends on it.

### 2.3 Run-up speed: level-tied commands, sprint episodes, speed gate — segment B
- **What:**
  - on harder obstacle levels, the commanded speed is raised (up to 2 m/s);
  - some flat episodes are sprints;
  - a speed gate raises the top speed only once the policy tracks the current one.
- **Why:** crossing a large obstacle needs momentum.
- **Problem:** the policy learned to stall at slow commands (route completion fell to 0.17–0.84).

### 2.4 Success bootstrap and the slow-command fix — segments B/D
- **What:**
  - success bootstrap: when an episode ends because the course was completed, the critic treats it as a continuation rather than a terminal state with zero future reward;
  - wider command range (0.4–0.8 m/s);
  - alive reward scaled with the commanded speed.
- **Why:** with a per-second alive reward, finishing the course early *ends* the reward stream, so the policy learned that dawdling pays.
- **Result:** route completion back to 1.00.
- **Interview angle:** a clear example of *reward hacking* through episode termination, and a fix that changes how termination is treated rather than adding another reward term.

### 2.5 Edge penalty, obstacle-zone relief, energy cost, gap demotion — segment C
- **What:**
  - edge penalty: penalise feet placed on obstacle edges;
  - zone relief: relax smoothness penalties near obstacles so the policy can move sharply;
  - energy cost: penalise mechanical power;
  - gap demotion: demote the gap level when the robot reaches the gap but fails to land.
- **Result:** no reliable gain. Gap demotion was the most useful part.

### 2.6 Take-off prior with a scheduled fade (APEX-style) — segment D
- **What:** near an edge, add a scripted crouch-and-push motion to the joint targets. Its weight fades from 1 to exactly 0 during training, so the final policy does not depend on it.
- **Idea:** borrowed from "action priors with an expiry" (APEX-style training): a hand-made motion guides early exploration toward jumping and then is removed.
- **Result:** the prior itself did not help (the policy did not adopt a jump), but this segment's run produced the best policy at the time, D1 (obstacle 0.79).

### 2.7 CPG fade near obstacles — segment E
- **What:** scale the CPG pattern down in the obstacle zone so the network has more direct control of the joints for take-off and landing.
- **Result:** fading by 0.6 made training collapse; 0.3 was stable but gave no clear gain.
- **Interview angle:** the structured prior from 1.1 is helpful for walking but limits athletic behaviour; removing it too quickly destroys what was learned.

### 2.8 Gap rewards — segment F
- **What:** a penalty for a foot inside the gap trench, a bonus for landing beyond the far lip, and a reward for body height over the gap.
- **Lesson:** the height reward first used a 0.30 m threshold that the robot never reached, so it never fired. With 0.27 m it became part of the best run (2.11).

### 2.9 Skill switch (gating between policies) — segment F
- **What:** two policies run behind a selector. BEST handles walking, hurdles, steps and narrow gaps; WIDE (trained more on gaps) takes over when the skill input reports a gap of at least 20 cm.
- **Why:** each policy was best at different obstacles; switching keeps the best of both without retraining.
- **Result:** best overall policy on 22 November (wide-gap success at 1.6 m/s 0.42–0.82 per level). Switching on narrow gaps hurt (a policy change 0.6 m before a small gap disturbed the stride), so the 20 cm threshold mattered.
- **Interview angle:** a simple *mixture of experts* with a hand-designed gate; its weaknesses are the discontinuity at the switch point and running two networks.

### 2.10 Teacher–student distillation (DAgger)
- **What:** train one student network to imitate the switch.
  - DAgger (Dataset Aggregation): the student drives the robot, and every state it visits is labelled with the teacher's action;
  - the student trains by regression on a growing buffer of these labels;
  - early on the teacher drives with probability β, which falls to 0.
- **Why DAgger and not plain behaviour cloning:** with cloning alone the student only sees the teacher's states. Its own small mistakes lead it to states it never trained on, and errors compound. DAgger collects labels on the student's own state distribution.
- **Result:** the student matched the switch except on narrow gaps (0.62, then 0.82, against 0.95). Diagnosis by comparing actions step by step: inside the gap zone the student copied WIDE everywhere, because the curriculum almost never produced narrow gaps for it to learn the size distinction. Drawing levels uniformly fixed most, not all, of it. Not adopted.
- **Interview angle:** distillation is only as good as the state coverage of the data; the diagnosis method (per-step action error against each teacher, binned by position) found the cause directly.

### 2.11 Adaptive level windows (simplified DORAEMON) — segment G
- **What:** replace the per-environment random-walk curriculum with one "top level" per obstacle type:
  - the top level moves up when success at it is at least 65 %, and down when it falls below 30 %;
  - a cooldown between changes acts as the trust region;
  - episodes are drawn from a window under the top level: 40 % at the top, 35 % from the two levels below it, 25 % uniform over the easier levels.
- **Idea:** DORAEMON (Tiboni et al., ICLR 2024) widens the training distribution only while success stays above a threshold, with a trust region on each change. This is a simplified, discrete version.
- **Why:** training effort concentrates at the frontier of what the policy can almost do, while easier levels stay in the mix to prevent forgetting.
- **Result: the largest single gain.** A 3-hour run went from 0.79 to 0.90, and gap success doubled. With the same rewards and the old curriculum, results were much weaker (0.83 in selection). The old curriculum pinned hurdle and step levels at 9 and let gap levels swing; the window held each type at its frontier (about level 7.3).
- **Interview angle:** *what* the agent trains on mattered more than reward tweaks. This is the core idea of automatic curriculum learning.

### 2.12 Longer training runs
- **What:** 3-hour fine-tunes (about 8,000 updates) instead of 17-minute screening runs.
- **Why:** the adaptive curriculum needs time to move up through the levels; short screening runs under-estimated what the methods could do.

### 2.13 Hind-leg fix 1: stronger stumble penalty and clearance reward
- **What:** the stumble penalty raised 5× and made sensitive to lighter contacts (a sideways-to-vertical force ratio of 1.5 instead of 4), plus a stronger hind-clearance reward (`--feet_stumble -5 1.5 --hind_clearance 2.5`).
- **Result:** obstacle 0.90 → 0.95; contacts at 1.6 m/s down about 15 %; falls nearly halved.

### 2.14 Per-contact diagnosis (data before the next fix)
- **What:** replay the policy and log every contact between a leg and an obstacle face: which leg, which part (foot, calf, thigh), the height on the face, the foot height at that moment, and the speed lost.
- **Finding:** almost all contacts were hind legs, and mostly the **shin and thigh while the foot was already lifted 12–26 cm**. The foot-clearance reward was satisfied, but the trailing shin still hit. This explained why rewarding foot height only moved the scrape between hurdle and step.

### 2.15 Hind-leg fix 2: whole-leg contact penalty with a gap anchor
- **What:**
  - `--hind_contact`: a penalty for any hind thigh, calf or foot touching a hurdle or step face; it does not apply on gaps;
  - `--gap_anchor`: an extra loss term in PPO, applied only on gap-zone states, that keeps the policy's mean action close to a frozen reference policy.
- **Why the anchor:** the policy's gap performance was the hardest-won result. The anchor lets hurdle and step behaviour change while gap behaviour stays put. This is a *regularisation toward a reference policy*, similar to the KL penalties used to stop fine-tuning from forgetting.
- **Result:** the final policy (K1/1000) has fewer contacts (3.92 → 3.23 per episode) and fewer falls (1.6 % → 0.9 %) at 1.6 m/s, with gap performance unchanged. In the viewer the stumble at speed is gone. A stronger penalty (−15) did not help.

### 2.16 Final gate — segment H
- **What:** one evaluation on seeds 50000+ that were never used for any decision, comparing the final policy with the earlier ones and the CPG baseline.
- **Why:** checkpoints were chosen by looking at results on seeds 30000+ and 40000+, so scores there are slightly optimistic. Only untouched seeds give an unbiased number.

---

## 3. Evaluation methodology (used throughout)

### 3.1 Three seed sets
- **30000+ (selection):** pick candidate checkpoints, 10–20 episodes per cell.
- **40000+ (confirmation):** compare the candidates, 40 episodes per cell.
- **50000+ (final gate):** used once.
- **Why:** consecutive checkpoints vary a lot. Picking the best of many on the same seeds you report would overstate the result; this is the same reason for a held-out test set in supervised learning.

### 3.2 Deterministic evaluation and proxy rewards
- Evaluations use the mean action (no exploration noise), with fixed seeds, so different policies face the same robot, command and terrain.
- Training reward is not used to pick policies: it includes shaping terms and exploration noise. One example: the foot-clearance reward was met while the shin still hit the obstacle.

### 3.3 Bit-identical replay checks
- Every new feature is an opt-in flag. Old checkpoints are replayed with the flag off and must reproduce the stored evaluation exactly, episode for episode. This guarantees that new code did not silently change old results.

### 3.4 Jump metrics and failure analysis
- Per episode: approach speed, peak body height over the obstacle, flight phases (all feet airborne), take-off distance, edge touchdowns, face contacts, and failure cause and place. These showed the policy crosses with fast, long strides (peak height about 0.22 m) rather than ballistic jumps.

---

## 4. What mattered, in one paragraph

The biggest gains came from **what the policy trained on and how training was set up**: the privileged critic, the slow-command (termination) fix, adaptive level windows with long runs, and two targeted hind-leg fixes found by diagnosis. Hand-designed motion priors (take-off prior, CPG fade), extra edge and zone rewards, and distillation gave little. The robot does not jump in the ballistic sense; it strides over obstacles with speed, and its hind legs still lightly touch the obstacle faces 2–3 times per episode.
