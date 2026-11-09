# Run guide: Phase 3 (waypoint iteration 2) and Phase 4 (height scan)

Run every command from the project root. The detailed results are in [documentation/waypoint_iter2.md](documentation/waypoint_iter2.md) and [documentation/phase4_height_scan.md](documentation/phase4_height_scan.md).

## 0. Setup

The system Python has no MuJoCo. Use the `drone_env` conda environment, which has MuJoCo 3.16 and torch:

```bash
conda activate drone_env        # or call /home/pd-2407/miniconda3/envs/drone_env/bin/python directly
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
python -m unittest test_routes test_waypoints test_waypoint_viewer test_height_scan test_iter2_tools test_terrain -v   # 78 tests
python test_audit_fixes.py                                                              # 8 audit checks
```

## 2. Phase 3: watch a policy

```bash
# Frozen iteration-2 policy in the interactive waypoint viewer, at a speed inside the 0.5-0.8 m/s gate range
python simulate.py --type waypoint --checkpoint logs/a1_waypoint_v2_ws_random_rv1/20261107_202740/ckpt_001400.pt --cmd_vel 0.65

# The same policy recorded offscreen on the original course (stops early when the course is finished)
python simulate.py --type waypoint --checkpoint logs/a1_waypoint_v2_ws_random_rv1/20261107_202740/ckpt_001400.pt \
    --cmd_vel 0.65 --record --duration 20 --output media/phase3_final_cmd065.mp4

# The known weakness: at 0.4 m/s, outside the gate range, expect a slow walk that may time out
python simulate.py --type waypoint --checkpoint logs/a1_waypoint_v2_ws_random_rv1/20261107_202740/ckpt_001400.pt --cmd_vel 0.4

# Iteration-1 baseline, for comparison
python simulate.py --type waypoint --checkpoint a1_waypoint_v1/20261025_212847/ckpt_003200.pt --cmd_vel 0.65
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
  python train.py --waypoints --random_routes --no_route_curriculum --route_level 1.0 \
      --init_from $P --max_iter 800 --seed $s $SPEC --save_interval 100 --torch_threads 2 \
      --experiment ${NAME}_s$s &
done; wait
```

**Step 2: select on seeds 30000+** (24 checkpoints, 80 episodes each). The printed table includes each run's `ckpt_000000`. It is saved after the first training update, so it is close to the parent but not identical, and its scores differ slightly between runs. `top` skips it, and step 3 evaluates the real parent through `$P`. The last checkpoint is often not the best.

```bash
python eval_waypoint_iter2.py --runs "logs/${NAME}_s*" --every 100 $SPEC --episodes 10 --workers 16 --out $V/finetune_select
CANDIDATES=$(top $V/finetune_select 3); echo $CANDIDATES
```

**Step 3: confirm on fresh seeds 40000+, next to the parent** (320 episodes each)

In a new terminal, paste step 0 and then run `CANDIDATES=$(top $V/finetune_select 3)` first.

```bash
python eval_waypoint_iter2.py --seed_base 40000 --episodes 40 $SPEC --workers 16 --checkpoints $P $CANDIDATES --out $V/finetune_confirm
python check_gate.py $V/finetune_confirm
C=$(top $V/finetune_confirm 1); echo "frozen checkpoint: $C"
```

Read this output before going on. `INSUFFICIENT-N` on the original course is expected here, because this step runs it only 40 times, but any `FAIL` on the checkpoint in `$C` means stop and do not use the final seeds. If the parent ranks first, the fine-tune did not help, and `$C` correctly stays the parent.

**Step 4: final gate, once only, on the frozen checkpoint** (seeds 50000+ are reserved; do not repeat this on another checkpoint)

In a new terminal, paste step 0 and then run `C=$(top $V/finetune_confirm 1); echo "frozen checkpoint: $C"` first. The block below refuses to start if `$SPEC`, `$V` or `$C` is empty, because an empty `$SPEC` would score the reserved seeds under the wrong 0.4–0.8 range.

```bash
if [ -z "$SPEC" ] || [ -z "$V" ] || [ -z "$C" ]; then
  echo "STOPPED: SPEC, V or C is empty. Nothing was run. See the note above."
else
  python eval_waypoint_iter2.py --seed_base 50000 --final_test --episodes 100 --random_divisor 10 $SPEC --checkpoints $C --out $V/final_gate
  python check_gate.py $V/final_gate

  python eval_waypoint_iter2.py --seed_base 50000 --final_test --episodes 100 --random_divisor 10 $SPEC --noise_push --checkpoints $C --out $V/final_gate_noise_push
  python check_gate.py $V/final_gate_noise_push
fi
```

The gate passes if `check_gate.py $V/final_gate` prints `GATE PASS`. The second report is the required noise and push check.

**Result (9 November): `GATE PASS` on both reports under 0.5–0.8 m/s, for the unchanged parent checkpoint. Step 4 has been used, so do not run it again.** See `documentation/waypoint_iter2.md` §5.2.

The three seeds share one parent, so they show fine-tuning variation only. The independent replication from 3200 is the seed-replication block below.

### Best configuration (warm start + random routes + v1)

```bash
python train.py --waypoints --random_routes --route_schedule linear --route_ramp_iters 1000 \
    --init_from a1_waypoint_v1/20261025_212847/ckpt_003200.pt \
    --max_iter 1500 --seed 42 --torch_threads 2 --experiment a1_waypoint_v2_ws_random_rv1
```

Matched control (fixed course): the same command without the three route flags, with `--experiment a1_waypoint_v2_ws_fixed_rv1`.

### Pending: training-seed replication (stopped part-way, not validated)

```bash
for s in 43 44; do
  python train.py --waypoints --random_routes --route_schedule linear --route_ramp_iters 1000 \
      --init_from a1_waypoint_v1/20261025_212847/ckpt_003200.pt --max_iter 1500 --seed $s \
      --torch_threads 2 --experiment a1_waypoint_v2_ws_random_rv1_s$s &
  python train.py --waypoints \
      --init_from a1_waypoint_v1/20261025_212847/ckpt_003200.pt --max_iter 1500 --seed $s \
      --torch_threads 2 --experiment a1_waypoint_v2_ws_fixed_rv1_s$s &
done; wait
```

About 8–10 minutes for all 4 runs in parallel (about 0.3 s per update with 2 threads each). Move the partial `logs/a1_waypoint_v2_ws_*_s43` and `_s44` folders aside first, so that selection does not include them. If they stay, the evaluator labels each run by its full path and never merges them.

### Next experiment: action-σ cap ablation (after the seed replication)

The learned σ stays at about 1.0–1.4 (see `documentation/waypoint_iter2.md` §3.2). Cap it from 0.8 down to 0.4 over 1,000 updates, and save every 100 updates for denser selection:

```bash
for s in 42 43 44; do
  python train.py --waypoints --random_routes --route_schedule linear --route_ramp_iters 1000 \
      --init_from a1_waypoint_v1/20261025_212847/ckpt_003200.pt --max_iter 1500 --seed $s \
      --std_cap 0.8 0.4 1000 --save_interval 100 --torch_threads 2 \
      --experiment a1_waypoint_v2_ws_random_rv1_stdcap_s$s &
done; wait
```

Compare against the uncapped `ws_random_rv1` seeds, on the same evaluation seeds. Check `action_std_mean` in `training_log.csv` to confirm the cap took effect.

### Optional: speed-specification change, starting from 3200 (see waypoint_iter2.md §5.1)

The remaining failures are timeouts at low commands: the policy walks well below 0.4–0.5 m/s commands on every robot, and weak motors make it worse. To retrain from the iteration-1 baseline under a 0.5 m/s minimum, train and evaluate with it explicitly:

```bash
python train.py --waypoints --random_routes --route_schedule linear --route_ramp_iters 1000 \
    --init_from a1_waypoint_v1/20261025_212847/ckpt_003200.pt --max_iter 1500 --seed 42 \
    --cmd_range 0.5 0.8 --save_interval 100 --torch_threads 2 --experiment a1_waypoint_v2_ws_random_rv1_cmd05
# evaluate under the same spec (labels get an @cmd0.5-0.8 suffix; never mix with default-spec numbers)
python eval_waypoint_iter2.py --runs "logs/a1_waypoint_v2_ws_random_rv1_cmd05" --every 100 --cmd_range 0.5 0.8 \
    --episodes 10 --workers 16 --out logs/waypoint_v2_validation/cmd05_select
```

### Other round-3 arms (for reference)

```bash
W=a1_waypoint_v1/20261025_212847/ckpt_003200.pt
python train.py --waypoints --init_from $W --max_iter 1500 --legacy_collision --experiment a1_waypoint_v2_ws_fixed_rv1_legacy
python train.py --waypoints --init_from $W --max_iter 1500 --reward_version v2 --experiment a1_waypoint_v2_ws_fixed_rv2
python train.py --waypoints --init_from $W --max_iter 1500 --random_routes --route_schedule linear --reward_version v2 --experiment a1_waypoint_v2_ws_random_rv2
python train.py --waypoints --init_from $W --max_iter 1500 --random_routes --route_schedule linear --entropy_coef 0.001 --experiment a1_waypoint_v2_ws_random_rv1_ent001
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
python eval_waypoint_iter2.py --runs "logs/a1_waypoint_v2_ws_*_s4[34]" --episodes 10 --workers 16 \
    --out logs/waypoint_v2_validation/warmstart_seeds43_44

# Confirm: chosen checkpoints on fresh seeds (320 episodes each), with the iteration-1 baseline alongside
python eval_waypoint_iter2.py --seed_base 40000 --episodes 40 --workers 16 \
    --checkpoints a1_waypoint_v1/20261025_212847/ckpt_003200.pt \
                  logs/a1_waypoint_v2_ws_random_rv1/20261107_202740/ckpt_001400.pt \
    --out logs/waypoint_v2_validation/confirm_<name>

# Zero-residual CPG baseline: add  --cpg_reference <any waypoint ckpt>

# Robustness: add --noise_push to keep training observation noise and pushes (same speed commands as without it)

# Gate check on any evaluation directory (exit code 0 only if every criterion passes)
python check_gate.py logs/waypoint_v2_validation/confirm_seed40000 --label ws_random_rv1/ckpt_001400

# Final gate (once only, on the frozen candidate): 100 episodes per fixed course, 10 per random course
python eval_waypoint_iter2.py --seed_base 50000 --final_test --episodes 100 --random_divisor 10 \
    --checkpoints <frozen candidate> --out logs/waypoint_v2_validation/final_gate
python check_gate.py logs/waypoint_v2_validation/final_gate
```

Selecting from dense checkpoints: add `--every 100` when the run used `--save_interval 100`.

Outputs: `summary.json` (completion with Wilson 95% interval, per-family and per-course rates, outcome rates, failures by goal, cross-track and heading error, saturation, clip fraction) and `episodes.csv` (one row per episode). A summary table is also printed to stdout.

Existing results: `logs/waypoint_v2_validation/{pilot_seed42, iter1_baselines, warmstart_seed42, confirm_seed40000, noise_push_seed40000, spec_cmd0.5_0.8_seed40000, spec_cmd0.6_0.8_seed40000, finetune_select, finetune_confirm, final_gate, final_gate_noise_push}`.

Iteration-1 audit replay (unchanged): `python audit_waypoint_iter1.py --include-wide-turns`. It expects the old checkpoints under `logs/a1_waypoint_v1/`. Copy or symlink `a1_waypoint_v1/` there first.

## 5. Phase 4: terrain-height scan

The scan is opt-in and off by default, so 46/47-dim observations and old checkpoints are unaffected.

### Visualizing the scan (`viz_height_scan.py`)

The script draws the 132 scan points where their rays hit the terrain, colored by terrain height: white = floor level, red = raised (8 cm or more = full red), blue = below the floor, magenta = no hit. Video and PNG output add a 12×11 heatmap of the grid (forward = up), with the min/max of the observation values the policy receives. The terrain presets are `flat`, `step`, `gap`, `ramp` and `mixed`, all 5 cm high along +x. Without `--checkpoint` the robot walks with the plain hand-coded gait. A 47-input checkpoint is widened with zero scan weights, so it walks exactly as trained.

```bash
# Live MuJoCo window (needs a display); drag to orbit, close the window to quit
python viz_height_scan.py --terrain mixed
python viz_height_scan.py --terrain mixed --checkpoint logs/a1_waypoint_v2_ws_random_rv1/20261107_202740/ckpt_001400.pt

# Still frames with the robot frozen at a chosen pose (good for checking the sensor)
python viz_height_scan.py --terrain step --static --x 1.1 --png scan_step.png            # step 0.4 m ahead
python viz_height_scan.py --terrain gap --static --x 1.5 --yaw 25 --png scan_gap.png     # grid turns with yaw

# Offscreen MP4 (about 2x real time to render)
python viz_height_scan.py --terrain mixed --duration 15 --record scan_mixed.mp4 \
    --checkpoint logs/a1_waypoint_v2_ws_random_rv1/20261107_202740/ckpt_001400.pt
```

What to expect: on a step, points on top read about 5 cm higher, and the observation h drops by 0.05 there. In a gap between raised plates, the floor shows as a white band. The robot has never been trained on terrain, so it may stumble on obstacles; that's expected before Phase 5.

### Training with the scan (flat ground; the step before Phase 5 obstacles)

`--height_scan --init_from <47-dim ckpt>` widens the network automatically. The new scan inputs start with zero weight, so update 0 behaves exactly like the parent; this is verified bit-for-bit in `test_iter2_tools.py`. Start from the best Phase 3 candidate, with routes at full difficulty:

```bash
python train.py --waypoints --random_routes --no_route_curriculum --route_level 1.0 --height_scan \
    --init_from logs/a1_waypoint_v2_ws_random_rv1/20261107_202740/ckpt_001400.pt \
    --max_iter 1000 --seed 42 --cmd_range 0.5 0.8 --save_interval 100 --torch_threads 2 --experiment a1_waypoint_scan_flat_s42
```

The speed range is 0.5–0.8 m/s, the specification under which the parent passed the Phase 3 gate. Pass `--cmd_range 0.5 0.8` to both training and evaluation, and report these results as "0.5–0.8 m/s".

Each step costs about 50% more CPU with the scan on; add `--height_scan_update_every 2` to halve that. Then check that flat-ground navigation has not degraded relative to the parent, on the same seeds. The eval script rebuilds the 179-dim env from the checkpoint automatically:

```bash
python eval_waypoint_iter2.py --runs "logs/a1_waypoint_scan_flat_s42" --every 100 --cmd_range 0.5 0.8 --episodes 10 --workers 16 \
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

Tests: `python -m unittest test_height_scan -v` (15 cases: flat, step, ramp, gap, yaw rotation, self-exclusion, dimensions, legacy restore).
Cost: about 0.18 ms per scan; `env.step` goes from 0.39 to 0.60 ms with the scan on.

Next for Phase 4 → 5: run the flat-ground scan training above and confirm there is no regression; then Phase 5 adds one low obstacle. See phase4_height_scan.md §6.

## 6. Demo media (GIFs for sharing)

Record an MP4, then convert it into a compact GIF with `make_gif.py` (default 640 px wide, 12.5 fps, 128 colours). A direct full-size GIF from `simulate.py` is about 37 MB; the converted ones are about 6–7 MB. Use `--width 480` for smaller files.

```bash
mkdir -p media
P3=logs/a1_waypoint_v2_ws_random_rv1/20261107_202740/ckpt_001400.pt   # Phase 3 policy
P4=logs/a1_waypoint_scan_flat_s42/20261109_211615/ckpt_000700.pt      # Phase 4 scan policy

# Phase 3: waypoint course, route map and 3D view (about 8 s; the recording stops when the course is finished)
python simulate.py --type waypoint --checkpoint $P3 --cmd_vel 0.65 --record --duration 20 --output media/phase3_waypoints.mp4
python make_gif.py media/phase3_waypoints.mp4 media/phase3_waypoints.gif

# Phase 4: height scan while walking over a 5 cm ramp (about 5 s), with the scan heatmap
python viz_height_scan.py --terrain ramp --duration 12 --record media/phase4_scan_ramp.mp4 --checkpoint $P4
python make_gif.py media/phase4_scan_ramp.mp4 media/phase4_scan_ramp.gif
```

The Phase 4 policy was trained on flat ground only; the 5 cm ramp is low enough that it crosses it, but it has not learned to use the scan yet.

## 7. Phase 5: obstacle terrain (hurdle, step, gap) with a level curriculum

Background, baselines and limits: [documentation/phase5_terrain.md](documentation/phase5_terrain.md). The terrain is opt-in (`--terrain`); everything above is unaffected.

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

**Step 1: train three seeds in parallel** (3,000 updates each, about 25–35 minutes)

```bash
for s in 42 43 44; do
  python train.py --waypoints --random_routes --no_route_curriculum --route_level 1.0 --height_scan --terrain \
      --init_from $P --max_iter 3000 --seed $s $SPEC --save_interval 100 --torch_threads 2 \
      --experiment ${NAME}_s$s &
done; wait
```

While it runs, `tail -f logs/${NAME}_s42/*/training_log.csv` or the console shows the level and crossing rate per type. Training-time crossing is noisy and understated (exploration noise is on); use the evaluation below to judge.

**Step 2: select on seeds 30000+** (every 200th checkpoint, 10 episodes per type and level)

```bash
python eval_terrain.py --runs "logs/${NAME}_s*" --every 200 --episodes 10 --workers 16 $SPEC --out $TV/${NAME}_select
CANDIDATES=$(ttop $TV/${NAME}_select 3); echo $CANDIDATES
```

**Step 3: confirm on seeds 40000+ against the baselines** (40 episodes per type and level)

```bash
python eval_terrain.py --seed_base 40000 --episodes 40 --workers 16 $SPEC \
    --checkpoints $P $CANDIDATES --cpg_reference $P --out $TV/${NAME}_confirm
C=$(ttop $TV/${NAME}_confirm 1); echo "best: $C"
```

Success for Phase 5 (plan Gate 4): `$C` crosses clearly more often than both the parent and `zero_residual_cpg`, for example at level 3 where the parent crosses almost never. `summary.json` has Wilson intervals per cell (`cross_wilson95`).

**Step 4: flat navigation must not regress** (the Phase 3 route suite; the parent scored 0.99)

```bash
python eval_waypoint_iter2.py --seed_base 40000 --episodes 40 $SPEC --workers 16 --checkpoints $P $C \
    --out logs/waypoint_v2_validation/${NAME}_flat_check
```

**Step 5: watch it**

```bash
python viz_height_scan.py --course hurdle --level 3 --checkpoint $C
python viz_height_scan.py --course gap --level 3 --checkpoint $C --record media/phase5_gap_L3.mp4 --duration 12
```

Paste the step 3 and step 4 tables back for the analysis.
