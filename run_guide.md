# Run guide: Phase 3 (waypoint iteration 2) and Phase 4 (height scan)

Run every command from the project root. The detailed results are in [documentation/waypoint_iter2.md](documentation/waypoint_iter2.md) and [documentation/phase4_height_scan.md](documentation/phase4_height_scan.md).

## 0. Setup

The system Python has no MuJoCo. Use the `drone_env` conda environment, which has MuJoCo 3.16 and torch:

```bash
conda activate drone_env        # or call the environment's python binary directly
```

Checkpoints:

| Path | What it is |
|---|---|
| `a1_waypoint_v1/20261025_212847/ckpt_003200.pt` | Iteration-1 baseline, used as the warm-start source |
| `a1_waypoint_v1/20261026_085423/ckpt_003800.pt` | Iteration-1 wide-turn alternative |
| `logs/a1_waypoint_v2_ws_random_rv1/20261107_202740/ckpt_001400.pt` | **Frozen iteration-2 policy.** Passed the final gate under 0.5–0.8 m/s (0.97); 0.88 on development seeds under 0.4–0.8 m/s |

`a1_waypoint_v1/` and `logs/` are git-ignored. Back up weights yourself.

## 1. Tests

```bash
python -m unittest discover -s tests -t . -v   # 103 tests
python tests/test_audit_fixes.py                                                              # 8 audit checks
```

## 2. Phase 3: watch a policy

```bash
# Frozen iteration-2 policy in the interactive waypoint viewer, at a speed inside the 0.5-0.8 m/s gate range
python scripts/simulate.py --type waypoint --checkpoint logs/a1_waypoint_v2_ws_random_rv1/20261107_202740/ckpt_001400.pt --cmd_vel 0.65

# The same policy recorded offscreen on the original course (stops early when the course is finished)
python scripts/simulate.py --type waypoint --checkpoint logs/a1_waypoint_v2_ws_random_rv1/20261107_202740/ckpt_001400.pt \
    --cmd_vel 0.65 --record --duration 20 --output media/phase3_final_cmd065.mp4

# The known weakness: at 0.4 m/s, outside the gate range, expect a slow walk that may time out
python scripts/simulate.py --type waypoint --checkpoint logs/a1_waypoint_v2_ws_random_rv1/20261107_202740/ckpt_001400.pt --cmd_vel 0.4

# Iteration-1 baseline, for comparison
python scripts/simulate.py --type waypoint --checkpoint a1_waypoint_v1/20261025_212847/ckpt_003200.pt --cmd_vel 0.65
```

`--cmd_vel` holds the speed command constant. Without it, the viewer uses the range saved in the checkpoint, which is 0.4–0.8 m/s for these policies and includes the low speeds excluded from the gate.

In the window, press Space to run or pause. Click the map to replace the goal, and Shift-click to add a waypoint.

## 3. Phase 3: training

### New `train.py` flags (iteration 2)

| Flag | Meaning |
|---|---|
| `--waypoints` | Waypoint task (47-dim observation). Required for everything below. |
| `--random_routes` | Sample a new training route at every reset (`a1_parkour_mujoco/routes.py`) |
| `--route_schedule linear --route_ramp_iters 1000` | Ramp route difficulty from 0 to 1 over N updates (recommended) |
| `--route_schedule success` | Success-gated curriculum (default). It never fires with the current exploration noise; see doc §3.2. |
| `--route_level X` | Initial route-difficulty level in [0, 1] |
| `--no_route_curriculum` | Keep route difficulty fixed at `--route_level` |
| `--reward_version v1\|v2\|v3\|v4` | v1 = iteration-1 weights (recommended); v2 = rebalanced (unstable); v3/v4 = v2 variants |
| `--init_from CKPT` | Warm start: weights only, fresh optimizer, iteration 0 |
| `--resume CKPT` | Continue a run: weights, optimizer, iteration, route level, RNG state. `--max_iter` is the **total** count, so it must exceed the saved iteration. |
| `--legacy_collision` | Restore the old calf-contact penalty bug (only for reproducing old runs) |
| `--entropy_coef X` | Override the PPO entropy coefficient (default 0.01) |
| `--std_cap START END ITERS` | Cap the action std, moving linearly START → END over ITERS updates (ablation) |
| `--cmd_range LO HI` | Commanded speed range in m/s (default 0.4 0.8). **A task-spec change**; also sets the route feasibility speed to LO. |
| `--save_interval N` | Checkpoint every N updates (default 200) |
| `--height_scan` | Phase 4: append the 132-point terrain scan (47 → 179 inputs). With `--init_from` a 47-dim checkpoint is widened automatically. |
| `--height_scan_update_every N` | Scan refresh period in policy steps (default 1; 2 halves the cost) |
| `--torch_threads N` | Limit torch threads; use 2 when running several jobs in parallel |

The collision fix is **on by default** in `train.py`.

### 3.1 Final fine-tune: the commands to run next

**Chosen specification: commanded speed 0.5–0.8 m/s** (decided 9 November; evidence in `documentation/waypoint_iter2.md` §5.1). This narrows the original 0.4–0.8 m/s task, so report every result below as "0.5–0.8 m/s". Result labels carry an `@cmd0.5-0.8` suffix automatically.

Run everything in one terminal from the project root, because later steps reuse the variables and the `top` helper from step 0. If you open a new terminal, paste step 0 again. Steps 3 and 4 also use variables set by earlier steps; their notes below say how to restore them.

**Step 0: setup**

```bash
conda activate drone_env

P=logs/a1_waypoint_v2_ws_random_rv1/20261107_202740/ckpt_001400.pt   # parent: current best candidate
NAME=a1_waypoint_finetune_cmd05
SPEC="--cmd_range 0.5 0.8"     # the evaluator defaults to 0.4-0.8, so every eval below must pass this
V=logs/waypoint_v2_validation

# Prints the N best checkpoints in an evaluation directory (each run's ckpt_000000, saved after one update, is skipped)
top() { python - "$1" "$2" <<'PY'
import json, sys
results = json.load(open(sys.argv[1] + "/summary.json"))["summary"].values()
ranked = sorted((r for r in results if not r["checkpoint"].endswith("ckpt_000000.pt")),
                key=lambda r: (r["completion"], r["min_family_completion"]), reverse=True)
print(" ".join(r["checkpoint"] for r in ranked[:int(sys.argv[2])]))
PY
}
```

**Step 1: train three seeds in parallel** (about 5 minutes; 800 updates, full route difficulty, a checkpoint every 100 updates)

```bash
for s in 42 43 44; do
  python scripts/train.py --waypoints --random_routes --no_route_curriculum --route_level 1.0 \
      --init_from $P --max_iter 800 --seed $s $SPEC --save_interval 100 --torch_threads 2 \
      --experiment ${NAME}_s$s &
done; wait
```

**Step 2: select on seeds 30000+** (24 checkpoints, 80 episodes each). The printed table includes each run's `ckpt_000000`. It is saved after the first training update, so it is close to the parent but not identical, and its scores differ slightly between runs. `top` skips it, and step 3 evaluates the real parent through `$P`. The last checkpoint is often not the best.

```bash
python scripts/eval_waypoint_iter2.py --runs "logs/${NAME}_s*" --every 100 $SPEC --episodes 10 --workers 16 --out $V/finetune_select
CANDIDATES=$(top $V/finetune_select 3); echo $CANDIDATES
```

**Step 3: confirm on fresh seeds 40000+, next to the parent** (320 episodes each)

In a new terminal, paste step 0 and then run `CANDIDATES=$(top $V/finetune_select 3)` first.

```bash
python scripts/eval_waypoint_iter2.py --seed_base 40000 --episodes 40 $SPEC --workers 16 --checkpoints $P $CANDIDATES --out $V/finetune_confirm
python scripts/check_gate.py $V/finetune_confirm
C=$(top $V/finetune_confirm 1); echo "frozen checkpoint: $C"
```

Read this output before going on. `INSUFFICIENT-N` on the original course is expected here, because this step runs it only 40 times, but any `FAIL` on the checkpoint in `$C` means stop and do not use the final seeds. If the parent ranks first, the fine-tune did not help, and `$C` correctly stays the parent.

**Step 4: final gate, once only, on the frozen checkpoint** (seeds 50000+ are reserved; do not repeat this on another checkpoint)

In a new terminal, paste step 0 and then run `C=$(top $V/finetune_confirm 1); echo "frozen checkpoint: $C"` first. The block below refuses to start if `$SPEC`, `$V` or `$C` is empty, because an empty `$SPEC` would score the reserved seeds under the wrong 0.4–0.8 range.

```bash
if [ -z "$SPEC" ] || [ -z "$V" ] || [ -z "$C" ]; then
  echo "STOPPED: SPEC, V or C is empty. Nothing was run. See the note above."
else
  python scripts/eval_waypoint_iter2.py --seed_base 50000 --final_test --episodes 100 --random_divisor 10 $SPEC --checkpoints $C --out $V/final_gate
  python scripts/check_gate.py $V/final_gate

  python scripts/eval_waypoint_iter2.py --seed_base 50000 --final_test --episodes 100 --random_divisor 10 $SPEC --noise_push --checkpoints $C --out $V/final_gate_noise_push
  python scripts/check_gate.py $V/final_gate_noise_push
fi
```

The gate passes if `check_gate.py $V/final_gate` prints `GATE PASS`. The second report is the required noise and push check.

**Result (9 November): `GATE PASS` on both reports under 0.5–0.8 m/s, for the unchanged parent checkpoint. Step 4 has been used, so do not run it again.** See `documentation/waypoint_iter2.md` §5.2.

The three seeds share one parent, so they show fine-tuning variation only. The independent replication from 3200 is the seed-replication block below.

### Best configuration (warm start + random routes + v1)

```bash
python scripts/train.py --waypoints --random_routes --route_schedule linear --route_ramp_iters 1000 \
    --init_from a1_waypoint_v1/20261025_212847/ckpt_003200.pt \
    --max_iter 1500 --seed 42 --torch_threads 2 --experiment a1_waypoint_v2_ws_random_rv1
```

Matched control (fixed course): the same command without the three route flags, with `--experiment a1_waypoint_v2_ws_fixed_rv1`.

### Pending: training-seed replication (stopped part-way, not validated)

```bash
for s in 43 44; do
  python scripts/train.py --waypoints --random_routes --route_schedule linear --route_ramp_iters 1000 \
      --init_from a1_waypoint_v1/20261025_212847/ckpt_003200.pt --max_iter 1500 --seed $s \
      --torch_threads 2 --experiment a1_waypoint_v2_ws_random_rv1_s$s &
  python scripts/train.py --waypoints \
      --init_from a1_waypoint_v1/20261025_212847/ckpt_003200.pt --max_iter 1500 --seed $s \
      --torch_threads 2 --experiment a1_waypoint_v2_ws_fixed_rv1_s$s &
done; wait
```

About 8–10 minutes for all 4 runs in parallel (about 0.3 s per update with 2 threads each). Move the partial `logs/a1_waypoint_v2_ws_*_s43` and `_s44` folders aside first, so that selection does not include them. If they stay, the evaluator labels each run by its full path and never merges them.

### Next experiment: action-σ cap ablation (after the seed replication)

The learned σ stays at about 1.0–1.4 (see `documentation/waypoint_iter2.md` §3.2). Cap it from 0.8 down to 0.4 over 1,000 updates, and save every 100 updates for denser selection:

```bash
for s in 42 43 44; do
  python scripts/train.py --waypoints --random_routes --route_schedule linear --route_ramp_iters 1000 \
      --init_from a1_waypoint_v1/20261025_212847/ckpt_003200.pt --max_iter 1500 --seed $s \
      --std_cap 0.8 0.4 1000 --save_interval 100 --torch_threads 2 \
      --experiment a1_waypoint_v2_ws_random_rv1_stdcap_s$s &
done; wait
```

Compare against the uncapped `ws_random_rv1` seeds, on the same evaluation seeds. Check `action_std_mean` in `training_log.csv` to confirm the cap took effect.

### Optional: speed-specification change, starting from 3200 (see waypoint_iter2.md §5.1)

The remaining failures are timeouts at low commands: the policy walks well below 0.4–0.5 m/s commands on every robot, and weak motors make it worse. To retrain from the iteration-1 baseline under a 0.5 m/s minimum, train and evaluate with it explicitly:

```bash
python scripts/train.py --waypoints --random_routes --route_schedule linear --route_ramp_iters 1000 \
    --init_from a1_waypoint_v1/20261025_212847/ckpt_003200.pt --max_iter 1500 --seed 42 \
    --cmd_range 0.5 0.8 --save_interval 100 --torch_threads 2 --experiment a1_waypoint_v2_ws_random_rv1_cmd05
# evaluate under the same spec (labels get an @cmd0.5-0.8 suffix; never mix with default-spec numbers)
python scripts/eval_waypoint_iter2.py --runs "logs/a1_waypoint_v2_ws_random_rv1_cmd05" --every 100 --cmd_range 0.5 0.8 \
    --episodes 10 --workers 16 --out logs/waypoint_v2_validation/cmd05_select
```

### Other round-3 arms (for reference)

```bash
W=a1_waypoint_v1/20261025_212847/ckpt_003200.pt
python scripts/train.py --waypoints --init_from $W --max_iter 1500 --legacy_collision --experiment a1_waypoint_v2_ws_fixed_rv1_legacy
python scripts/train.py --waypoints --init_from $W --max_iter 1500 --reward_version v2 --experiment a1_waypoint_v2_ws_fixed_rv2
python scripts/train.py --waypoints --init_from $W --max_iter 1500 --random_routes --route_schedule linear --reward_version v2 --experiment a1_waypoint_v2_ws_random_rv2
python scripts/train.py --waypoints --init_from $W --max_iter 1500 --random_routes --route_schedule linear --entropy_coef 0.001 --experiment a1_waypoint_v2_ws_random_rv1_ent001
```

Each run writes `logs/<experiment>/<timestamp>/`: `config.json` and `training_log.csv`, which includes the new columns `nav_*_rate`, `route_level`, `fail_at_goal*`, `mean_reward_clipped`, `mean_torque_saturation` and `rew_*` per term. It also saves a `ckpt_*.pt` every 200 updates.

## 4. Phase 3: evaluation (frozen validation suite)

`eval_waypoint_iter2.py` runs 16 fixed courses: original, mirror, ±30° bearing, wide ±1.2 m, and 10 frozen random routes. Actions are deterministic, with no noise or pushes.

| Seed base | Use |
|---|---|
| `30000` (default) | Checkpoint selection |
| `40000` | Confirmation of selected candidates |
| `50000` | **Final gate test only.** Requires `--final_test`; run it once, on the frozen candidate. |

```bash
# Select: every 200th checkpoint of one or more runs (80 episodes per checkpoint)
python scripts/eval_waypoint_iter2.py --runs "logs/a1_waypoint_v2_ws_*_s4[34]" --episodes 10 --workers 16 \
    --out logs/waypoint_v2_validation/warmstart_seeds43_44

# Confirm: chosen checkpoints on fresh seeds (320 episodes each), with the iteration-1 baseline alongside
python scripts/eval_waypoint_iter2.py --seed_base 40000 --episodes 40 --workers 16 \
    --checkpoints a1_waypoint_v1/20261025_212847/ckpt_003200.pt \
                  logs/a1_waypoint_v2_ws_random_rv1/20261107_202740/ckpt_001400.pt \
    --out logs/waypoint_v2_validation/confirm_<name>

# Zero-residual CPG baseline: add  --cpg_reference <any waypoint ckpt>

# Robustness: add --noise_push to keep training observation noise and pushes (same speed commands as without it)

# Gate check on any evaluation directory (exit code 0 only if every criterion passes)
python scripts/check_gate.py logs/waypoint_v2_validation/confirm_seed40000 --label ws_random_rv1/ckpt_001400

# Final gate (once only, on the frozen candidate): 100 episodes per fixed course, 10 per random course
python scripts/eval_waypoint_iter2.py --seed_base 50000 --final_test --episodes 100 --random_divisor 10 \
    --checkpoints <frozen candidate> --out logs/waypoint_v2_validation/final_gate
python scripts/check_gate.py logs/waypoint_v2_validation/final_gate
```

Selecting from dense checkpoints: add `--every 100` when the run used `--save_interval 100`.

Outputs: `summary.json` (completion with Wilson 95% interval, per-family and per-course rates, outcome rates, failures by goal, cross-track and heading error, saturation, clip fraction) and `episodes.csv` (one row per episode). A summary table is also printed to stdout.

Existing results: `logs/waypoint_v2_validation/{pilot_seed42, iter1_baselines, warmstart_seed42, confirm_seed40000, noise_push_seed40000, spec_cmd0.5_0.8_seed40000, spec_cmd0.6_0.8_seed40000, finetune_select, finetune_confirm, final_gate, final_gate_noise_push}`.

Iteration-1 audit replay (unchanged): `python scripts/audit_waypoint_iter1.py --include-wide-turns`. It expects the old checkpoints under `logs/a1_waypoint_v1/`. Copy or symlink `a1_waypoint_v1/` there first.

## 5. Phase 4: terrain-height scan

The scan is opt-in and off by default, so 46/47-dim observations and old checkpoints are unaffected.

### Visualizing the scan (`viz_height_scan.py`)

The script draws the 132 scan points where their rays hit the terrain, colored by terrain height: white = floor level, red = raised (8 cm or more = full red), blue = below the floor, magenta = no hit. Video and PNG output add a 12×11 heatmap of the grid (forward = up), with the min/max of the observation values the policy receives. The terrain presets are `flat`, `step`, `gap`, `ramp` and `mixed`, all 5 cm high along +x. Without `--checkpoint` the robot walks with the plain hand-coded gait. A 47-input checkpoint is widened with zero scan weights, so it walks exactly as trained.

```bash
# Live MuJoCo window (needs a display); drag to orbit, close the window to quit
python scripts/viz_height_scan.py --terrain mixed
python scripts/viz_height_scan.py --terrain mixed --checkpoint logs/a1_waypoint_v2_ws_random_rv1/20261107_202740/ckpt_001400.pt

# Still frames with the robot frozen at a chosen pose (good for checking the sensor)
python scripts/viz_height_scan.py --terrain step --static --x 1.1 --png scan_step.png            # step 0.4 m ahead
python scripts/viz_height_scan.py --terrain gap --static --x 1.5 --yaw 25 --png scan_gap.png     # grid turns with yaw

# Offscreen MP4 (about 2x real time to render)
python scripts/viz_height_scan.py --terrain mixed --duration 15 --record scan_mixed.mp4 \
    --checkpoint logs/a1_waypoint_v2_ws_random_rv1/20261107_202740/ckpt_001400.pt
```

What to expect: on a step, points on top read about 5 cm higher, and the observation h drops by 0.05 there. In a gap between raised plates, the floor shows as a white band. The robot has never been trained on terrain, so it may stumble on obstacles; that's expected before Phase 5.

### Training with the scan (flat ground; the step before Phase 5 obstacles)

`--height_scan --init_from <47-dim ckpt>` widens the network automatically. The new scan inputs start with zero weight, so update 0 behaves exactly like the parent; this is verified bit-for-bit in `test_iter2_tools.py`. Start from the best Phase 3 candidate, with routes at full difficulty:

```bash
python scripts/train.py --waypoints --random_routes --no_route_curriculum --route_level 1.0 --height_scan \
    --init_from logs/a1_waypoint_v2_ws_random_rv1/20261107_202740/ckpt_001400.pt \
    --max_iter 1000 --seed 42 --cmd_range 0.5 0.8 --save_interval 100 --torch_threads 2 --experiment a1_waypoint_scan_flat_s42
```

The speed range is 0.5–0.8 m/s, the specification under which the parent passed the Phase 3 gate. Pass `--cmd_range 0.5 0.8` to both training and evaluation, and report these results as "0.5–0.8 m/s".

Each step costs about 50% more CPU with the scan on; add `--height_scan_update_every 2` to halve that. Then check that flat-ground navigation has not degraded relative to the parent, on the same seeds. The eval script rebuilds the 179-dim env from the checkpoint automatically:

```bash
python scripts/eval_waypoint_iter2.py --runs "logs/a1_waypoint_scan_flat_s42" --every 100 --cmd_range 0.5 0.8 --episodes 10 --workers 16 \
    --checkpoints logs/a1_waypoint_v2_ws_random_rv1/20261107_202740/ckpt_001400.pt \
    --out logs/waypoint_v2_validation/scan_flat_select
```

On flat ground the scan is nearly constant, so the honest expectation is "no worse than the parent". Its benefit can only appear once Phase 5 adds terrain.

**Result (9 November):** `logs/a1_waypoint_scan_flat_s42/20261109_211615/ckpt_000700.pt` matched the parent on seeds 40000+ (0.99, route suite 276/280 against 278/280). It is the starting point for Phase 5. Details: `documentation/phase4_height_scan.md` §7.

### Using the scan in code

```python
from a1_parkour_mujoco.config import A1EnvConfig
from a1_parkour_mujoco.env import A1FlatEnv

cfg = A1EnvConfig()
cfg.waypoint.enabled = True
cfg.height_scan.enabled = True          # appends 132 values -> 179-dim waypoint observation
env = A1FlatEnv(cfg)
obs = env.reset()
scan = obs[-env._height_scanner.num_points:].reshape(env._height_scanner.grid_shape)   # (12, 11), x-major
print(obs.shape, scan.min(), scan.max())  # flat ground at reset: (179,) -0.03 -0.03
```

| Setting (`cfg.height_scan`) | Default |
|---|---|
| Grid | x −0.45…1.2 m, y −0.75…0.75 m, 0.15 m spacing (12 × 11), yaw-aligned |
| Value | `clip(base_z − 0.3 − terrain_z, −1, 1)`; a step reads negative, a gap positive |
| Missed ray (no hit within 3 m) | `+1.0` (never NaN) |
| `update_every` | 1 (50 Hz); use 2 to halve the cost |

Tests: `python -m unittest discover -s tests -t . -v` (15 cases: flat, step, ramp, gap, yaw rotation, self-exclusion, dimensions, legacy restore).
Cost: about 0.18 ms per scan; `env.step` goes from 0.39 to 0.60 ms with the scan on.

Next for Phase 4 → 5: run the flat-ground scan training above and confirm there is no regression; then Phase 5 adds one low obstacle. See phase4_height_scan.md §6.

## 6. Demo media (GIFs for sharing)

Record an MP4, then convert it into a compact GIF with `make_gif.py` (default 640 px wide, 12.5 fps, 128 colours). A direct full-size GIF from `simulate.py` is about 37 MB; the converted ones are about 6–7 MB. Use `--width 480` for smaller files.

```bash
mkdir -p media
P3=logs/a1_waypoint_v2_ws_random_rv1/20261107_202740/ckpt_001400.pt   # Phase 3 policy
P4=logs/a1_waypoint_scan_flat_s42/20261109_211615/ckpt_000700.pt      # Phase 4 scan policy

# Phase 3: waypoint course, route map and 3D view (about 8 s; the recording stops when the course is finished)
python scripts/simulate.py --type waypoint --checkpoint $P3 --cmd_vel 0.65 --record --duration 20 --output media/phase3_waypoints.mp4
python scripts/make_gif.py media/phase3_waypoints.mp4 media/phase3_waypoints.gif

# Phase 4: height scan while walking over a 5 cm ramp (about 5 s), with the scan heatmap
python scripts/viz_height_scan.py --terrain ramp --duration 12 --record media/phase4_scan_ramp.mp4 --checkpoint $P4
python scripts/make_gif.py media/phase4_scan_ramp.mp4 media/phase4_scan_ramp.gif
```

The Phase 4 policy was trained on flat ground only; the 5 cm ramp is low enough that it crosses it, but it has not learned to use the scan yet.

## 7. Phase 5: obstacle terrain (hurdle, step, gap) with a level curriculum

Background, baselines and limits: [documentation/phase5_terrain.md](documentation/phase5_terrain.md).

**11 November results and the recommended next commands: [documentation/phase5_handoff.md](documentation/phase5_handoff.md).** Use `--terrain_reward --no_stall_terminate` (the stall termination collapses training). The terrain is opt-in (`--terrain`); everything above is unaffected.

### New options

| Option | Meaning |
|---|---|
| `train.py --terrain` | Each episode samples flat, hurdle, step or gap (0.25 each). Obstacle episodes use a straight course with goals at 1.8, 3.2 and 5.5 m and the obstacle at 2.5 m; flat episodes keep the random routes. Needs `--waypoints`; use with `--height_scan`. |
| `--terrain_weights F H S G` | Sampling weights for flat, hurdle, step, gap |
| `--terrain_initial_level N` | Starting level 0–9 for every obstacle type (also what `--resume` restarts from) |
| `--terrain_fixed_level N` | Keep every obstacle at level N (no curriculum) |
| `eval_terrain.py` | Crossing and success rates per obstacle type and level (default levels 0, 3, 6, 9; 0.5–0.8 m/s) |
| `viz_height_scan.py --course hurdle\|step\|gap --level N` | Watch a training obstacle at a given level |

Levels: hurdle 3 → 20 cm, step 2 → 20 cm, gap 5 → 40 cm. An environment's level for a type rises after an episode whose base got past 3.2 m, and falls after one that never reached 2.3 m. The training log has `terrain_<type>_level` and `terrain_<type>_cross_rate` columns, also printed every 10 updates.

### 7.1 Train and validate (run in one terminal)

**Step 0: setup**

```bash
conda activate drone_env

P=logs/a1_waypoint_scan_flat_s42/20261109_211615/ckpt_000700.pt   # parent: Phase 4 scan policy
NAME=a1_terrain_v1
SPEC="--cmd_range 0.5 0.8"
TV=logs/terrain_validation

# Prints the N checkpoints with the highest mean crossing rate over hurdle, step and gap
ttop() { python - "$1" "$2" <<'PY'
import json, sys
s = json.load(open(sys.argv[1] + "/summary.json"))["summary"].values()
score = lambda r: sum(r["by_type"][k]["cross_rate"] for k in ("hurdle", "step", "gap")) / 3
ranked = sorted((r for r in s if not r["checkpoint"].endswith("ckpt_000000.pt")), key=score, reverse=True)
print(" ".join(r["checkpoint"] for r in ranked[:int(sys.argv[2])]))
PY
}
```

**Step 1: train three seeds in parallel** (1,500 updates each with 64 envs, about 35 minutes)

```bash
for s in 42 43 44; do
  python scripts/train.py --waypoints --random_routes --no_route_curriculum --route_level 1.0 --height_scan --terrain \
      --terrain_reward --no_stall_terminate --swing_boost --num_envs 64 --std_cap 1.0 0.5 1000 \
      --init_from $P --max_iter 1500 --seed $s $SPEC --save_interval 100 --torch_threads 2 \
      --experiment ${NAME}_s$s &
done; wait
```

While it runs, `tail -f logs/${NAME}_s42/*/training_log.csv` or the console shows the level and crossing rate per type. Training-time crossing is noisy and understated (exploration noise is on); use the evaluation below to judge.

**Result (11 November):** `logs/a1_terrain_swing64_cap_s42/20261111_213205/ckpt_000300.pt` passed Gate 4 on seeds 40000+ (pooled hurdle crossing 0.483 vs 0.308 for `parent_swing.pt` and 0.100 for the Phase 4 parent; Hurdle L0/L3/L6 = 0.88 / 0.28 / 0.30, Step L0 = 1.00, flat route suite = 0.93). Details: [documentation/phase5_handoff.md](documentation/phase5_handoff.md) §10.

**Step 2: select on seeds 30000+** (every 200th checkpoint, 10 episodes per type and level)

```bash
python scripts/eval_terrain.py --runs "logs/${NAME}_s*" --every 200 --episodes 10 --workers 16 $SPEC --out $TV/${NAME}_select
CANDIDATES=$(ttop $TV/${NAME}_select 3); echo $CANDIDATES
```

**Step 3: confirm on seeds 40000+ against the baselines** (40 episodes per type and level)

```bash
python scripts/eval_terrain.py --seed_base 40000 --episodes 40 --workers 16 $SPEC \
    --checkpoints $P $CANDIDATES --cpg_reference $P --out $TV/${NAME}_confirm
C=$(ttop $TV/${NAME}_confirm 1); echo "best: $C"
```

Success for Phase 5 (plan Gate 4): `$C` crosses clearly more often than both the parent and `zero_residual_cpg`, for example at level 3 where the parent crosses almost never. `summary.json` has Wilson intervals per cell (`cross_wilson95`).

**Step 4: flat navigation must not regress** (the Phase 3 route suite; the parent scored 0.99)

```bash
python scripts/eval_waypoint_iter2.py --seed_base 40000 --episodes 40 $SPEC --workers 16 --checkpoints $P $C \
    --out logs/waypoint_v2_validation/${NAME}_flat_check
```

**Step 5: watch it**

```bash
python scripts/viz_height_scan.py --course hurdle --level 3 --checkpoint $C
python scripts/viz_height_scan.py --course gap --level 3 --checkpoint $C --record media/phase5_gap_L3.mp4 --duration 12
```

Paste the step 3 and step 4 tables back for the analysis.

### 7.1 Contact-physics fix and per-leg swing (12 November)

Two simulator bugs are fixed in `a1_parkour_mujoco/terrain.py`. **Every Phase 5 number before 12 November was measured with them present, so re-evaluate before you compare.**
1. MuJoCo's static bounding-volume tree does not follow terrain boxes that are moved at run time, so contacts with a raised step or hurdle were dropped and feet sank into the obstacle. The terrain model now disables the midphase.
2. Without a gap, the runway now extends 1 m under the landing box, so rear feet can no longer wedge in the 2 mm seam at x = 2.5 m.

New opt-in flags (all off by default; old checkpoints replay unchanged apart from the physics fix):
- `--swing_per_leg` (train, `eval_terrain.py`, `viz_height_scan.py --course`): each leg lifts based on the terrain ahead of its own foot. The calf folds first, then the thigh reaches forward, and the rear stance moves forward near an obstacle. Implies `--swing_boost`.
- `--stumble_calf` (train): the stumble penalty also counts shin hits.

**Watch the Gate 4 policy in the fixed sim** (window; add `--record out.mp4` for a video):
```bash
C=logs/a1_terrain_swing64_cap_s42/20261111_213205/ckpt_000300.pt
python scripts/viz_height_scan.py --checkpoint $C --course step   --level 6 --swing_per_leg
python scripts/viz_height_scan.py --checkpoint $C --course hurdle --level 6 --swing_per_leg
python scripts/viz_height_scan.py --checkpoint $C --course gap    --level 6 --swing_per_leg
python scripts/viz_height_scan.py --checkpoint $C --course mixed  --level 6 --swing_per_leg   # hurdle, step, gap in turn; prints a running tally
```

**Quick score table** (12 episodes per cell, about 3 minutes):
```bash
python scripts/eval_terrain.py --checkpoints $C --swing_per_leg --types hurdle step gap --levels 0 3 6 9 \
    --episodes 12 --workers 16 --cmd_range 0.5 0.8 --out logs/terrain_validation/fixsim_perleg
```
Result on 12 Nov (seeds 30000+, crossing rate), without retraining:

| | L0 | L3 | L6 | L9 |
|---|---|---|---|---|
| hurdle, old swing → per-leg | 0.83 → 0.83 | 0.17 → 0.42 | 0.17 → 0.33 | 0 → 0 |
| step | 1.00 → 1.00 | 0.33 → 0.83 | 0.08 → 0.08 | 0 → 0 |
| gap | 0.67 → 0.33 | 0.08 → 0.25 | 0 → 0 | 0 → 0 |

L6–L9 need a retrain in the fixed simulator. Warm-start from the Gate 4 checkpoint (its curriculum starts from scratch at level 0):
```bash
C=logs/a1_terrain_swing64_cap_s42/20261111_213205/ckpt_000300.pt
for s in 42 43; do
  python scripts/train.py --waypoints --random_routes --no_route_curriculum --route_level 1.0 --height_scan --terrain \
      --terrain_reward --no_stall_terminate --swing_per_leg --stumble_calf --num_envs 64 --std_cap 1.0 0.5 1000 \
      --init_from $C --max_iter 1500 --seed $s --cmd_range 0.5 0.8 --save_interval 100 --torch_threads 2 \
      --experiment a1_terrain_fix_perleg_s$s &
done; wait
python scripts/eval_terrain.py --runs "logs/a1_terrain_fix_perleg_s*" --swing_per_leg --every 100 --levels 0 3 6 9 \
    --episodes 10 --workers 16 --cmd_range 0.5 0.8 --out logs/terrain_validation/fix_perleg_select
```
Then confirm the best checkpoint on seeds 40000+ with the Step 3 command above, adding `--swing_per_leg`. The baselines must also be re-run in the fixed simulator.

### 7.2 Posture reward and obstacle-skill input (12 November, evening)

Selection eval of the 7.1 retrain (`logs/terrain_validation/fix_perleg_select`): **the best checkpoints are early**: s42/300 and s43/100 both average 0.44 crossing over the obstacle cells. Late checkpoints get worse, and s42/1300 walks on flat ground with a steady -0.31 rad (18°) roll at 0.30 m/s against a 0.64 command. The curriculum level is therefore not a reliable sign of a good checkpoint. Warm-start from s42/300 and train for a shorter run.

New opt-in flags:
- `--posture_reward`: roll penalty `-10 x roll^2` per second everywhere. Outside the obstacle zone, the orientation penalty is multiplied by 5 and the residual action is penalized (`-0.1 x mean(a^2)` per second). These terms are added after the `>= 0` reward clip, so they always apply.
- `--skill_obs`: 5 privileged teacher inputs appended after the height scan: `[walk, climb (hurdle/step), jump (gap)]` one-hot inside the obstacle zone, distance to the obstacle edge, and obstacle size. Warm starts widen 179 → 184 with zero columns.

Train (4 runs in parallel, 800 updates, checkpoint every 50; gaps sampled twice as often):
```bash
B=logs/a1_terrain_fix_perleg_s42/20261112_183115/ckpt_000300.pt
COMMON="--waypoints --random_routes --no_route_curriculum --route_level 1.0 --height_scan --terrain \
  --terrain_reward --no_stall_terminate --swing_per_leg --stumble_calf --posture_reward --num_envs 64 \
  --std_cap 1.0 0.5 600 --terrain_weights 0.2 0.25 0.25 0.3 --init_from $B --max_iter 800 \
  --cmd_range 0.5 0.8 --save_interval 50 --torch_threads 2"
for s in 42 43; do
  python scripts/train.py $COMMON --seed $s --experiment a1_terrain_posture_s$s &
  python scripts/train.py $COMMON --skill_obs --seed $s --experiment a1_terrain_posture_skill_s$s &
done; wait
```

Select (seeds 30000+):
```bash
python scripts/eval_terrain.py --runs "logs/a1_terrain_posture*" --swing_per_leg --every 50 --levels 0 3 6 9 \
    --episodes 10 --workers 20 --cmd_range 0.5 0.8 --out logs/terrain_validation/posture_select
```

### 7.3 Posture v2 and front-leg brace (12 November, night)

Selection of the 7.2 run (`logs/terrain_validation/posture_select`): best `a1_terrain_posture_s42/.../ckpt_000400.pt` (0.46; step L6 0.7) and `a1_terrain_posture_skill_s42/.../ckpt_000150.pt` (0.46). Diagnosis and the new terms: `documentation/phase5_handoff.md` §15.

New flags:
- `--posture_v2` (implies `--posture_reward`): hip-abduction penalty `-2 x sum(hip_dev^2)` everywhere, body-height penalty `-100 x (h - 0.26)^2` outside the zone, in-zone pitch penalty `-5 x max(0, |pitch| - 0.25)^2`, and a hind-foot clearance reward `+0.5` in the zone.
- `--front_brace 0.2` (with `--swing_per_leg`, hurdles only): while a hind leg lifts over the hurdle and both front feet are past it, the front legs hold a stance with the feet 0.2 rad forward instead of trotting.
- `eval_terrain.py` and `viz_height_scan.py` accept `--front_brace X` as an override.

Train (4 runs in parallel, about 20–25 min):
```bash
A=logs/a1_terrain_posture_s42/20261112_194726/ckpt_000400.pt
K=logs/a1_terrain_posture_skill_s42/20261112_194726/ckpt_000150.pt
COMMON="--waypoints --random_routes --no_route_curriculum --route_level 1.0 --height_scan --terrain \
  --terrain_reward --no_stall_terminate --swing_per_leg --stumble_calf --posture_reward --posture_v2 \
  --front_brace 0.2 --num_envs 64 --std_cap 1.0 0.5 600 --terrain_weights 0.2 0.3 0.25 0.25 \
  --max_iter 800 --cmd_range 0.5 0.8 --save_interval 50 --torch_threads 2"
for s in 42 43; do
  python scripts/train.py $COMMON --init_from $A --seed $s --experiment a1_terrain_brace_s$s &
  python scripts/train.py $COMMON --init_from $K --skill_obs --seed $s --experiment a1_terrain_brace_skill_s$s &
done; wait
```
Select (seeds 30000+). Report crossing **and** success: on hurdles, a gap between the two means the robot fell after crossing.
```bash
python scripts/eval_terrain.py --runs "logs/a1_terrain_brace*" --swing_per_leg --every 50 --levels 0 3 5 6 9 \
    --episodes 10 --workers 20 --cmd_range 0.5 0.8 --out logs/terrain_validation/brace_select
```

### 7.4 Specialist test: all obstacles vs hurdle + step only (12 November, night)

Question: does training on gaps interfere with hurdles and steps? The two arms are identical apart from `--terrain_weights`, and both warm-start from the hurdle-best checkpoint `brace_skill_s43/550` (handoff §16).

```bash
H=logs/a1_terrain_brace_skill_s43/20261112_205159/ckpt_000550.pt
COMMON="--waypoints --random_routes --no_route_curriculum --route_level 1.0 --height_scan --terrain \
  --terrain_reward --no_stall_terminate --swing_per_leg --stumble_calf --posture_reward --posture_v2 \
  --front_brace 0.2 --skill_obs --num_envs 64 --std_cap 1.0 0.5 600 --init_from $H \
  --max_iter 800 --cmd_range 0.5 0.8 --save_interval 50 --torch_threads 2"
for s in 42 43; do
  python scripts/train.py $COMMON --terrain_weights 0.2 0.3 0.25 0.25 --seed $s --experiment a1_spec_all_s$s &
  python scripts/train.py $COMMON --terrain_weights 0.2 0.4 0.4 0    --seed $s --experiment a1_spec_hs_s$s &
done; wait
```

Evaluate both arms on the same cells. Gap is included for both, so the hurdle+step arm also shows how much gap skill it loses:
```bash
python scripts/eval_terrain.py --runs "logs/a1_spec_*" --swing_per_leg --every 50 --levels 0 3 5 6 9 \
    --episodes 10 --workers 20 --cmd_range 0.5 0.8 --out logs/terrain_validation/spec_select
```

How to read it:
- Compare hurdle and step crossing **and success** at L3–L6, using each arm's best 2–3 checkpoints from both seeds.
- **Confound:** with gaps removed, the hurdle+step arm sees about 1.5× more hurdle and step episodes in the same 800 updates. If it wins, part of the gain may come from data rather than interference. To separate the two, also run the all-obstacles arm for 1200 updates (`--max_iter 1200`, same experiment names with a `_long` suffix) and compare at matched hurdle/step episode counts.
- Confirm the winner on seeds 40000+ (40 episodes per cell) before concluding.

### 7.5 Hind-leg lift, roll and hip symmetry; all-terrain retrain (12 November, late)

The specialist test (§7.4, handoff §16.4) found no evidence that gaps hurt hurdles and steps, so this run trains on all obstacles.

New flags (all off or unchanged by default):
- `--rear_lift_scale X`: multiplies the hind legs' per-leg lift (1.0 = unchanged).
- `--rear_knee_lift X`: in-phase hind thigh flexion. Tested and rejected (more hind-leg hits; handoff §17); keep at 0.
- `--hind_clearance X`: overrides the hind-foot clearance reward weight (`--posture_v2` sets 0.5).
- `--posture_roll X`: overrides the roll penalty (default -10).
- `--hip_sym X`: left/right hip-abduction symmetry penalty. It penalizes a lean but not a mirrored splay.
- `--desired_kl 0.005`: smaller PPO steps (the default target is 0.02), against the drift away from the warm start seen in every run so far.

Train (3 seeds in parallel, about 20–25 min):
```bash
B=logs/a1_spec_hs_s42/20261112_214940/ckpt_000500.pt
COMMON="--waypoints --random_routes --no_route_curriculum --route_level 1.0 --height_scan --terrain \
  --terrain_reward --no_stall_terminate --swing_per_leg --stumble_calf --posture_reward --posture_v2 \
  --front_brace 0.2 --skill_obs --rear_lift_scale 1.4 --hind_clearance 1.0 --posture_roll -20 --hip_sym -4 \
  --desired_kl 0.005 --num_envs 64 --std_cap 1.0 0.5 600 --terrain_weights 0.2 0.3 0.25 0.25 \
  --init_from $B --max_iter 800 --cmd_range 0.5 0.8 --save_interval 50 --torch_threads 2"
for s in 42 43 44; do
  python scripts/train.py $COMMON --terrain_initial_level 4 --seed $s --experiment a1_hind_L4_s$s &
done; wait
```
`--terrain_initial_level 4` matters: levels restart at 0 in every run, and promotion is limited to one level per finished episode of each type (about one per 78 updates per environment), so without it about 470 of the 800 updates go to levels the warm start already passes.

Select (seeds 30000+):
```bash
python scripts/eval_terrain.py --runs "logs/a1_hind_L4_s*" --swing_per_leg --every 50 --levels 0 3 5 6 9 \
    --episodes 10 --workers 20 --cmd_range 0.5 0.8 --out logs/terrain_validation/hind_L4_select
```
Result: best `logs/a1_hind_L4_s44/20261112_230711/ckpt_000650.pt` (handoff §18, [phase5_challenges.md](documentation/phase5_challenges.md)).

## Using all CPU cores: `--num_workers` (13 November)

Without the flag, `train.py` steps every environment in the main process, one after another, so a run uses about one core and a larger `--num_envs` only makes each update slower. `--num_workers K` splits the environments over K worker processes (`num_envs / K` each). One message per worker per step carries the actions of its whole block. Worker k seeds its NumPy stream with `seed * 1000 + k`, so a run is reproducible for a given (seed, `num_envs`, `num_workers`), but it does not reproduce a `--num_workers 1` run. `--num_workers 1` (the default) is unchanged.

Measured on this machine (28 cores), with the §7.5 hind-run flags:

| setting | time per update | samples per update | samples/s | memory (PSS) |
|---|---|---|---|---|
| `--num_envs 64`, 1 process, `--torch_threads 2` | 3.5 s | 1 536 | 440 | ~1.4 GB |
| `--num_envs 256 --num_workers 24 --torch_threads 4` | **3.0 s** | 6 144 | **2 050** | **~3.1 GB** |
| `--num_envs 512 --num_workers 24` | ~6.5 s | 12 288 | ~1 900 | ~4.6 GB |

- Each worker uses about 100 MB. The worker processes do not load PyTorch: `math_utils.py` imports it lazily, and the main script is not re-imported in the workers.
- Simulation alone tops out at about 5 500 environment steps/s with 24–26 workers. Above that the cores are full, so 512 environments give no more samples per second.
- More PyTorch threads made it slower: with 8 threads an update took 3.3 s, with 12 threads 4.2 s, because they compete with the workers. Keep `--torch_threads 4`.
- Run **one** such run at a time. Two runs with 24 workers each oversubscribe the cores. For seeds in parallel, split the cores: for example 3 runs × `--num_envs 128 --num_workers 8 --torch_threads 1`.
- PPO uses the same 4 mini-batches and 5 epochs, so a mini-batch is 1 536 samples at 256 environments. The warm-start checkpoints load unchanged.
- Curriculum levels are kept per environment (one `ObstacleTerrain` each), so a level still moves at the same rate per update; more environments do not make the curriculum faster. What grows is the data per update: 4× the samples and 4× the obstacle attempts at each level, which is what helps a rare behaviour such as a jump get learned. Keep `--max_iter` and `--std_cap` as before; each update now takes about 3.0 s instead of 3.5 s.

Example (the §7.5 run with 256 environments):
```bash
python scripts/train.py $COMMON --num_envs 256 --num_workers 24 --torch_threads 4 \
  --terrain_initial_level 4 --seed 44 --experiment a1_hind_L4_n256_s44
```
`$COMMON` from §7.5 contains `--num_envs 64` and `--torch_threads 2`; the later values on the command line win in argparse, so the line above overrides them.

## Presentation media (14 November)

Side-by-side comparison videos and plots for Phases 3–5 are in `media/presentation/` (local; `media/` is not committed). Its `README.md` lists every clip and plot with the measured rates and the talking points.

```bash
python scripts/make_presentation_videos.py      # all comparison clips -> media/presentation/videos
python scripts/make_presentation_plots.py       # all plots -> media/presentation/plots
# a single clip: the same evaluation episode (same seed) for each policy, side by side
python scripts/make_comparison_videos.py terrain --type step --level 6 --seed 40000 \
    --checkpoints <before.pt> <after.pt> --labels "Before" "After" --out media/cmp.mp4
```
Both scripts read `logs/terrain_validation/presentation_compare` and `logs/waypoint_v2_validation/presentation_compare`; the commands that produce them are at the top of `media/presentation/README.md`.

## 8. Phase 5, jump plan (Phase-5.1 onward; handoff §19)

Every phase below adds opt-in flags only, so older checkpoints replay unchanged. Paste this setup block into each new terminal:

```bash
conda activate drone_env
BEST=logs/a1_hind_L4_s44/20261112_230711/ckpt_000650.pt      # current best (handoff §18, §20)
HS=logs/a1_spec_hs_s42/20261112_214940/ckpt_000500.pt        # its warm start
G4=logs/a1_terrain_swing64_cap_s42/20261111_213205/ckpt_000300.pt   # 11 Nov Gate 4 checkpoint
P4=logs/a1_waypoint_scan_flat_s42/20261109_211615/ckpt_000700.pt    # Phase 4 parent (flat only)
TV=logs/terrain_validation
SPEC="--cmd_range 0.5 0.8"
```

### 8.1 Phase-5.1: reference table with jump metrics (no training)

`eval_terrain.py` now also records jump metrics for every episode (`jump_metrics.py`). They go to `episodes.csv` and to `summary.json` under each cell's `jump` key, and a second table is printed:

| column | meaning |
|---|---|
| `v_app` | mean forward speed while the base is 0.75 m to 0.25 m before the first edge [m/s] |
| `peak` | highest base height above the obstacle top while within 0.3 m of the obstacle [m] |
| `fly%` | episodes with a flight phase (no robot-terrain contact) of at least 40 ms near the obstacle |
| `fly_s` | mean longest flight near the obstacle [s] |
| `to_F` / `to_H` | take-off distance: last contact of the front / hind feet before the first edge [m] |
| `edge` | foot touchdowns within 5 cm of an edge, per episode |
| `riser` | contacts on near-vertical terrain faces (riser, hurdle side, gap wall, box corner), per episode |
| main failure | most common cause (`gap_fall`, `riser_hit`, `edge_slip`, or the terminal) and where it happened |

**Step 1: tests** (seconds)
```bash
python -m unittest discover -s tests -t . -v
```

**Step 2: reference table on confirmation seeds 40000+** (5 policies, levels 0–9, 40 episodes per cell; about 10 min on 24 workers)
```bash
python scripts/eval_terrain.py --seed_base 40000 --levels 0 1 2 3 4 5 6 7 8 9 --episodes 40 --workers 24 $SPEC \
    --checkpoints $BEST $HS $G4 $P4 --cpg_reference $P4 --out $TV/phase51_reference
```

**Step 3: Gate 4 in the fixed simulator** (pooled crossing per type with 95 % Wilson intervals; Gate 4 holds if `$BEST`'s hurdle interval lies above both `zero_residual_cpg` and the Phase 4 parent)
```bash
python - $TV/phase51_reference <<'PY'
import json, sys
s = json.load(open(sys.argv[1] + "/summary.json"))["summary"]
for label, r in s.items():
    print(label)
    for kind, t in r["by_type"].items():
        lo, hi = t["cross_wilson95"]
        print(f"   {kind:7s} cross {t['cross_rate']:.3f} [{lo:.3f}, {hi:.3f}]  success {t['success_rate']:.3f}")
PY
```

**Step 4: flat route suite, non-regression** (the Phase 4 parent scores 0.99; the best policy 0.78, handoff §21.1). `--skill_obs` checkpoints get the constant flat-ground skill input automatically.
```bash
python scripts/eval_waypoint_iter2.py --seed_base 40000 --episodes 40 $SPEC --workers 24 --checkpoints $P4 $BEST \
    --out logs/waypoint_v2_validation/phase51_flat_check
```

**Step 5: look at the jumps** (live window; then an offscreen MP4 of the same seed for both policies)
```bash
python scripts/viz_height_scan.py --course hurdle --level 9 --checkpoint $BEST
python scripts/viz_height_scan.py --course gap --level 5 --checkpoint $BEST
python scripts/make_comparison_videos.py terrain --type hurdle --level 9 --seed 40000 \
    --checkpoints $G4 $BEST --labels "Gate 4 (11 Nov)" "Best (s44/650)" --out media/phase51_hurdle_L9.mp4
```

Paste the step 2 output (both tables), step 3 and step 4 back. The step 2 table becomes the reference that every later phase is compared against.

### 8.2 Segment A: new baseline at 256 environments, with and without the privileged critic

Revised phase order: handoff §22. `--privileged_critic` gives the critic (training only) 25 extra values, listed in the `critic_extra` docstring in `env.py`:
- terrain type and size, distances to the first and last edge, curriculum level;
- true body-frame velocity, height above the surface, foot contacts and the foot edge mask;
- friction, mass offset and motor strength;
- two take-off prior slots for segment D.

The actor is unchanged. When warm-starting from s44/650, the critic's first layer gets zero columns for the new inputs, so the starting value function is identical (tested). The saved `policy_config.critic_obs_dim` lets every evaluator load these checkpoints unchanged. The overhead is about 4 % per update.

Shared settings (paste after the §8 setup block):
```bash
A_COMMON="--waypoints --random_routes --no_route_curriculum --route_level 1.0 --height_scan --terrain \
  --terrain_reward --no_stall_terminate --swing_per_leg --stumble_calf --posture_reward --posture_v2 \
  --front_brace 0.2 --skill_obs --rear_lift_scale 1.4 --hind_clearance 1.0 --posture_roll -20 --hip_sym -4 \
  --desired_kl 0.005 --std_cap 1.0 0.5 600 --terrain_weights 0.2 0.3 0.25 0.25 --terrain_initial_level 4 \
  --init_from $BEST --cmd_range 0.5 0.8 --max_iter 800 --save_interval 50 \
  --num_envs 256 --num_workers 24 --torch_threads 4"
```

**Train** (4 runs, one after another, because each uses all cores; about 1.25 s per update, about 17 min per run, about 70 min in total):
```bash
for s in 42 43; do
  python scripts/train.py $A_COMMON --seed $s --experiment a1_A0_base_s$s
  python scripts/train.py $A_COMMON --privileged_critic --seed $s --experiment a1_A1_priv_s$s
done
```
To check progress: `tail -n 2 logs/a1_A*_s*/*/training_log.csv`. In the log, compare `value_loss` between the arms; the privileged critic should be lower. Per-type levels are logged as `terrain_*_level`.

**Watch a run while it trains, or the result** (window; any checkpoint):
```bash
python scripts/viz_height_scan.py --course hurdle --level 6 --checkpoint logs/a1_A1_priv_s42/<run>/ckpt_000400.pt
```

After training, tell me. I run selection (seeds 30000+), confirmation with jump metrics (40000+) and the flat route suite, and pick the A winner. That winner is the warm start and control for segment B.

**Result (20 November, handoff §24):** the privileged critic wins. The winner is `logs/a1_A1_priv_s42/20261120_192136/ckpt_000400.pt`: obstacle success 0.59 (s44/650: 0.51), hurdle and step levels 6–9 0.62 (0.40), flat route suite 0.98 (0.78). So `A_WIN` is that checkpoint and `A_FLAG="--privileged_critic"`.

### 8.3 Segment B: run-up speed and the flat-route regression

**Measured first, without training** (`logs/terrain_validation/speedcheck_cmd*`, flat course, constant command, 20 episodes): the best policy reaches 1.03 m/s at a 1.0 command and 1.25 m/s at 1.5, with flat success 1.00 at both. So the gait can go fast; the policy just under-tracks low commands (0.56 m/s at 0.65). No new gait actions are needed. Speed alone costs hurdle L6 success (0.90 → 0.60 at 1.0 m/s, through riser hits), so speed has to come together with the take-off work (segments C and D).

New flags (all off by default; old checkpoints replay bit-identically, checked on 80 reference episodes):

| flag | effect |
|---|---|
| `--level_cmd 1.5` | obstacle episodes: command range rises with level, from 0.5–0.8 at L0 to 0.85–1.5 at L9 |
| `--sprint 0.2 1.5` | 20 % of flat episodes draw commands from 0.8–1.5 |
| `--speed_gate 1.0 0.1 0.85 100` | the extended commands are capped at 1.0 m/s; the cap rises by 0.1 each time the last 100 sprint episodes track at least 85 % of their command. Logged as `speed_cap` and `sprint_track_ratio`, and saved for `--resume` |
| `--posture_residual_scope obstacle` | the posture residual penalty no longer applies in flat episodes |

Evaluators ignore all four by default, so every policy is still scored at `--cmd_range` (0.5–0.8). `eval_terrain.py --level_cmd` scores obstacles with the checkpoint's level-tied commands instead (label suffix `+lvlcmd`). `viz_height_scan.py --cmd_vel V` holds the command constant.

**Train.** `A_WIN` is the segment-A winner I report, and `A_FLAG` is `--privileged_critic` if the critic arm won (empty otherwise). Six runs, one after another, about 17 min each:
```bash
A_WIN=logs/a1_A1_priv_s42/20261120_192136/ckpt_000400.pt     # segment A winner (handoff §24)
A_FLAG="--privileged_critic"
B_COMMON="${A_COMMON/--init_from $BEST/--init_from $A_WIN} $A_FLAG"
SPEED="--level_cmd 1.5 --sprint 0.2 1.5 --speed_gate 1.0 0.1 0.85 100"
for s in 42 43; do
  python scripts/train.py $B_COMMON --seed $s --experiment a1_B0_ctrl_s$s
  python scripts/train.py $B_COMMON $SPEED --seed $s --experiment a1_B1_speed_s$s
  python scripts/train.py $B_COMMON $SPEED --posture_residual_scope obstacle --seed $s --experiment a1_B2_speedfree_s$s
done
```
In `training_log.csv`, `speed_cap` should climb from 1.0 toward 1.5 in B1 and B2, and `sprint_track_ratio` shows the tracking.

**Watch** (window): the same hurdle at the standard command and at speed:
```bash
python scripts/viz_height_scan.py --course hurdle --level 6 --checkpoint <B checkpoint> --cmd_vel 0.65
python scripts/viz_height_scan.py --course hurdle --level 6 --checkpoint <B checkpoint> --cmd_vel 1.2
python scripts/viz_height_scan.py --course gap --level 5 --checkpoint <B checkpoint> --cmd_vel 1.3
```

After training I run selection, confirmation (at the standard commands and with `--level_cmd`) and the flat route suite. The B winner must restore the flat route suite (≥ 0.95) and raise approach speed without losing obstacle success.

**Result (22 November, `phase_5_plus/B_run_up_speed.md`):**
- The absolute speed gate could never open; it was fixed in two steps (`--speed_gate_relative`, frozen reference).
- Speed arms with the working gate (B3 up to 2.0 m/s, B4 with `--level_cmd_widen`) are the best obstacle policies at their own commands: obstacle success up to 0.625 and approach speed about 0.85 m/s at hurdle L6.
- But they stall at 0.5 m/s commands (route suite 0.17–0.84, all timeouts), and this gets worse the longer the speed training runs.
- **B winner: `logs/a1_B0_ctrl_s42/20261121_231249/ckpt_000250.pt`** (control arm, no speed flags; obstacle 0.596, route 1.00).
- Next: a low-command fix (B5, reward incentive at the course end), then segment C (commands in `phase_5_plus/C_edge_zone.md`).

The phase 5+ training queues, selection and confirmation scripts are in `phase_5_plus/scripts/` (see `phase_5_plus/README.md`).

### 8.4 Segment C: edge penalty, obstacle-zone relief, gap demotion

New flags (all off by default; old checkpoints replay bit-identically, checked on 120 reference episodes):

| flag | effect |
|---|---|
| `--edge_penalty -1.0` | per second, per foot in contact within 5 cm (along x) of an obstacle edge (Extreme Parkour `feet_edge`); added after the ≥ 0 reward clip so it always acts. Logged as `rew_feet_edge` |
| `--penalty_ramp 300` | the edge penalty starts at 0.2 of its weight and reaches full weight after 300 updates |
| `--zone_relief 0.3` | inside the obstacle zone, the torque, joint-acceleration, action-rate and action-magnitude penalties are multiplied by 0.3 |
| `--zone_energy=-5e-5` | inside the zone, charges positive mechanical power (braking is free). Write it with `=`, because argparse rejects `-5e-5` as a separate value |
| `--gap_demote` | gap curriculum: an episode that reaches the gap but does not land beyond it lowers the level. Today the gap level stays stuck near 4 (handoff §18) |

**Calibration** (best policy, hurdle and step L3/L6 and gap L3, in-zone steps): per step, torque −1.8e-4, joint acceleration −2.2e-3, action rate −1.2e-3. The penalties that resist a push-off are joint acceleration and action rate, not torque, so the relief scales all four. The mean positive power is 197 W, so −5e-5 per W·s costs the same as the torque term on the current gait.

**Train.** `B_WIN` and `B_FLAGS` are the segment-B winner and its flags, which I report. Six runs, about 17 min each:
```bash
B_WIN=<B winner checkpoint>
B_FLAGS="<B winner flags, e.g. --level_cmd 1.5 --sprint 0.2 1.5 --speed_gate 1.0 0.1 0.85 100>"
C_COMMON="${A_COMMON/--init_from $BEST/--init_from $B_WIN} $A_FLAG $B_FLAGS"
for s in 42 43; do
  python scripts/train.py $C_COMMON --edge_penalty -1.0 --penalty_ramp 300 --seed $s --experiment a1_C1_edge_s$s
  python scripts/train.py $C_COMMON --zone_relief 0.3 --zone_energy=-5e-5 --seed $s --experiment a1_C2_zone_s$s
  python scripts/train.py $C_COMMON --gap_demote --seed $s --experiment a1_C3_gapdemote_s$s
done
```
The control is the B winner itself, already measured. Arms that each help are combined (one 2-seed confirmation run) before D.

**Watch** (window):
```bash
python scripts/viz_height_scan.py --course step --level 6 --checkpoint <C checkpoint> --cmd_vel 1.0
python scripts/viz_height_scan.py --course gap --level 4 --checkpoint <C checkpoint> --cmd_vel 1.2
```
What should change: C1, fewer edge touchdowns and hind feet taking off further from the edge; C2, a stronger push-off near obstacles (higher `peak`); C3, the gap level moving in training (`terrain_gap_level`) instead of sitting near 4.

**Result (22 November; `phase_5_plus/C_edge_zone.md`, `B_run_up_speed.md` §10).** C was run together with B5 (`phase_5_plus/scripts/chain_B5C.sh`): every arm used speed up to 2.0 m/s and `--success_bootstrap`, warm-started from the A winner, and B5 was the control.
- No C term gives a reliable gain over B5. C1 (edge penalty) is worse.
- Best checkpoints:
  - `logs/a1_B5_succbs_s42/20261122_023749/ckpt_000750.pt`: level-tied obstacle 0.710, standard 0.629, route 0.91;
  - `logs/a1_C3_gapdemote_s43/20261122_043916/ckpt_000650.pt`: standard 0.652, route 0.89.
- Both remain below the route requirement of 0.95 (residual timeouts at slow commands). The policy that meets the specification is still B0 s42/250.

**Update (22 November, evening):**
- The slow-command stall was fixed by `--cmd_range 0.4 0.8` (training only) and `--alive_cmd_ref 0.8`; the route suite is 1.00 on the 40000+ seeds.
- **Best policy: `logs/a1_D1_prior_s43/20261122_155650/ckpt_000700.pt`** (obstacle 0.792, levels 6–9 0.89, gap 0.49, route 1.00). Details: `phase_5_plus/D_takeoff_prior.md` §6.

### 8.5 Segment D: take-off prior with a scheduled fade

`--takeoff_prior LEAD DUR HIND_DELAY CROUCH PUSH_F PUSH_H HIP` adds a scripted motion to the joint targets, once per obstacle episode:
- it starts when the front feet are LEAD m before the first edge;
- each leg runs a crouch (first 40 % of DUR) and then a push (last 60 %); the hind legs start HIND_DELAY s later.

`--prior_fade START END` sets its weight: 1 until update START, then a cosine fade to exactly 0 at END. `train.py` refuses END ≥ `--max_iter`, so every run ends without the prior. `--prior_types hurdle gap` restricts it to those obstacles. The weight and the motion phase are critic inputs [23] and [24].

Every checkpoint stores the weight it was trained with (`prior_weight`). `eval_terrain.py` and `viz_height_scan.py` replay that weight by default, and `--prior_weight 0` scores without the prior. With the fade above, checkpoints from update END on are prior-free, and those are the ones that count. `viz_height_scan.py --prior_params <7 values>` adds the prior to any policy, so search results can be watched.

**Open-loop search** (`search_takeoff.py`, best policy, command 1.0, seeds 30000+; `logs/terrain_validation/takeoff_*`):
- 64 parameter sets in two grids, 10 episodes per cell. No set beats the no-prior policy by more than the noise. Stronger pushes raise the peak base height over the obstacle (0.23 → 0.29 m) but lower success.
- Three candidates confirmed with 30 episodes per cell (seeds 31000+): no-prior 0.39 overall; mild 0.34; crouch-only 0.32; strong 0.28.
- Almost all of the loss is on steps (step L6 0.63 → about 0.3). On hurdles and gaps the mild prior is about neutral (hurdle L6/L8 0.60/0.27 against 0.60/0.20; gap L3/L5 0.50/0.20 against 0.53/0.23).
- So the prior is restricted to hurdles and gaps, and two strengths go into training, where the policy adapts to the motion.

Before training I re-run the search on the C winner (faster policy), and the parameters below are updated if it changes the ranking:
```bash
python scripts/search_takeoff.py --checkpoint $C_WIN --cmd 1.0 --prior_types hurdle gap --out logs/terrain_validation/takeoff_search_C
```

**Train** (warm start from the C winner with its flags; 4 runs, about 17 min each). The weight is 1 until update 300, fades to 0 by update 600, and the last 200 updates are prior-free:
```bash
C_WIN=<C winner checkpoint>
C_FLAGS="<C winner flags>"
D_COMMON="${A_COMMON/--init_from $BEST/--init_from $C_WIN} $A_FLAG $B_FLAGS $C_FLAGS --prior_fade 300 600 --prior_types hurdle gap"
for s in 42 43; do
  python scripts/train.py $D_COMMON --takeoff_prior 0.15 0.3 0.1 0.2 0.4 0.4 0.3 --seed $s --experiment a1_D1_prior_mild_s$s
  python scripts/train.py $D_COMMON --takeoff_prior 0.25 0.2 0.1 0.5 0.8 0.8 0.3 --seed $s --experiment a1_D2_prior_strong_s$s
done
```
`prior_weight` in `training_log.csv` shows the schedule. Only checkpoints from update 600 on (weight 0) are candidates.

**Watch** (window):
```bash
# the prior on the current best policy, before any training (mild, then strong)
python scripts/viz_height_scan.py --course hurdle --level 8 --checkpoint $BEST --cmd_vel 1.0 --prior_params 0.15 0.3 0.1 0.2 0.4 0.4 0.3
python scripts/viz_height_scan.py --course gap --level 5 --checkpoint $BEST --cmd_vel 1.0 --prior_params 0.25 0.2 0.1 0.5 0.8 0.8 0.3
# a trained D policy without the prior (update 600 or later)
python scripts/viz_height_scan.py --course hurdle --level 8 --checkpoint <D checkpoint> --cmd_vel 1.2 --prior_weight 0
```
Success criterion (handoff §19): flight phases and a higher `peak` at levels 5–7 on prior-free checkpoints, with no loss on levels 0–6 or on the flat route suite.
