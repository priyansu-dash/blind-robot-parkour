# Phase 4: terrain-height observations (height scan)

**Date:** 7 November 2026, updated 9 November. **Status:** the sensor is implemented, unit-tested and profiled. It is opt-in and **disabled by default**. A scan-enabled policy has been trained on flat ground and matches the Phase 3 policy (§7). Phase 5 obstacle training has not started.

This follows Phase 4 of the implementation plan ("Add a terrain-height grid using MuJoCo ray queries … Pass condition: the sample dimensions are correct, values are finite, and known surfaces produce the expected measurements") and steps 13–14 of `waypoint_iter1.md` §9E. The work was done in parallel with Phase 3 iteration 2, as that review allows ("Phase 4 height-query development may proceed with frozen weights for integration").

## 1. Files

| File | Change |
|---|---|
| `a1_parkour_mujoco/height_scan.py` | New. `HeightScanner`: the yaw-aligned vertical-ray grid. |
| `a1_parkour_mujoco/config.py` | New `HeightScanConfig` dataclass (`enabled=False`) and field `A1EnvConfig.height_scan`. |
| `a1_parkour_mujoco/env.py` | About 12 added lines: build the scanner when enabled, add its size to `observation_space_dim`, reset its cache in `reset()`, and append the scan last in `_compute_obs()`. |
| `test_height_scan.py` | New. 15 unittest cases. |

To enable the scan, pass `train.py --height_scan`, or set `env_cfg.height_scan.enabled = True` before building the env. Evaluation tools rebuild the scan-enabled environment from the checkpoint's saved config.

## 2. Design

### Frame conventions
- **Origin:** the base (freejoint) position projected onto the horizontal plane.
- **Axes:** a yaw-only frame. +x is forward along the base heading, +y is left, +z is world up. Roll and pitch are ignored, so the grid stays horizontal while the trunk rocks during the gait. A test checks this at 0.4 rad pitch.
- **Ray:** each sample casts one vertical ray straight down, starting at world z = `base_z + ray_start_height`.
- **Ordering:** row-major with x as the slow index, `index = ix * len(y_points) + iy`. The vector is appended after every existing observation entry, so indices 0–45 (flat) or 0–46 (waypoint) keep their meaning.

### Value (reference height)

```
h = clip(base_z − ref_offset − terrain_z, −1, 1)      [m], ref_offset = 0.3
```

This matches the original teacher's `measured_heights` term (`root_z − 0.3 − heights`, clipped to ±1):
- Flat ground at nominal height gives h ≈ 0. The A1 resets at 0.27 m, so standing on flat ground reads about −0.03 to −0.06.
- A step or hurdle **above** the floor gives **negative** h.
- A gap or drop **below** the floor gives **positive** h.

### Grid size and why
The grid is 12 × 11 = **132 samples**. x runs from −0.45 to 1.20 m and y from −0.75 to 0.75 m, both at 0.15 m spacing. This is the same as the original teacher's measured points, which keeps the observation comparable to the paper.
- **Forward reach (1.2 m):** at the 0.4–0.8 m/s waypoint-course speeds this gives about 1.5–3 s of preview, which is several A1 strides of roughly 0.25–0.35 m each. Even at 1.47 m/s, the highest flat-ground speed measured so far, it is still about 0.8 s. That is enough to adjust gait before a step, and it covers the approach-plus-takeoff distance Phase 5 will need.
- **Rear reach (0.45 m):** covers the hind feet, which sit about 0.18 m behind the base, plus margin. This lets the policy see what the rear legs are about to step over or off.
- **Lateral reach (±0.75 m):** covers the foot track, about ±0.13 m, plus the extra width needed while turning on waypoint routes.
- **Resolution (0.15 m):** finer than the narrowest planned features. The first Phase 5 obstacle is a low step or hurdle, and planned gaps are at least 0.2 m, so every feature spans at least one sample row. Narrow hurdles thinner than 0.15 m in x can fall between rows. If Phase 5 uses thin hurdles, refine x near the robot rather than shrinking the whole grid.

### Invalid rays
If a ray hits nothing within `max_ray_dist = 3 m` (a bottomless gap, or past the edge of the world), it is treated as terrain deeper than the clip range: **h = +1.0** (`miss_value = clip[1]`). This is never NaN or inf. A finite pit 0.5 m deep reads its true value, +0.5. `last_valid` holds the per-ray hit mask for diagnostics; it is not part of the observation.

### Self-exclusion
In the A1 XML, the robot's collision geoms are in **group 0**, the same group as the floor. MuJoCo's `bodyexclude` argument removes only a single body, not the whole leg tree. So during `scan()`, the sensor moves every geom in the robot's kinematic tree into an otherwise-unused geom group (group 5 here) and passes a `geomgroup` mask that disables that group. It restores the original groups in a `finally` block. The swap lasts about 0.2 ms inside one single-threaded call, so the renderer never sees it. The tests confirm two things: an unfiltered ray at a leg location does hit the robot, the filtered scan sees only the floor, and `geom_group` is restored exactly afterwards. Construction raises an error if terrain geoms already use all six groups.

### Update rate
`update_every = 1` means the scan refreshes at every 20 ms policy step (50 Hz), as in the original teacher. With `update_every = k`, the cached scan is reused for k−1 steps, and `reset()` always forces a fresh scan.

### Known limitations
- **A ray that starts inside a geom passes through it.** Terrain whose top is above `base_z + ray_start_height` (1.0 m above the base by default) is therefore missed. This is fine for the planned obstacles of 0.4 m or less. Raise `ray_start_height` before adding taller structures.
- `mj_ray` ignores fully transparent geoms (alpha = 0), so terrain must be drawn with alpha > 0.
- Height-scan noise is not implemented yet. The env's noise vector touches only indices below 30. Add scan noise and dropout with the Phase 5 robustness work, and record them in the config.
- The scan reads base pose from `qpos`, which is current after `mj_step`. Static terrain geometry does not lag. A terrain geom that moves at runtime would be one physics substep (5 ms) stale.

## 3. Verification

### New tests: `python -m unittest test_height_scan -v` → **15/15 OK**

| Test | What it checks |
|---|---|
| shape / layout / flat | Shape (132,), grid (12, 11), index order; flat ground gives h = 0 exactly at base_z = 0.3 |
| reference height | Base at 0.42 m gives h = 0.12 everywhere |
| robot exclusion | Robot geoms in group 0 placed over sample points are ignored; `geom_group` restored |
| known step | Box with top at 0.2 m over x ∈ [0.5, 1.0] gives h = −0.2 on exactly the x = 0.6, 0.75, 0.9 rows and 0 elsewhere |
| ramp | Slope 0.2 starting at x = 0.3 gives terrain_z = 0.2(x − 0.3) to 1e-9 |
| bottomless gap | Gap x ∈ (0.5, 0.8) with no floor: rays invalid, h = +1.0 fill, finite |
| shallow pit + clipping | 0.5 m pit gives +0.5; 1.2 m pillar clips to −1 |
| yaw + translation | At yaw 90° and base (2, 1), local (0.6, 0.15) maps to world (1.85, 1.6); a step in world +y appears ahead; at yaw 0 the same step appears on the left |
| roll/pitch | Pitched trunk still samples a horizontal grid |
| decimation | `update_every = 3` caches, refreshes on step 3, and `reset()` forces a refresh |
| random poses | 50 random positions/yaws, including off the terrain edge: always finite and within [−1, 1] |
| invalid config | Empty grid, inverted clip, `update_every = 0` all rejected |
| default dims | Flat 46, waypoint 47; `HeightScanConfig().enabled` is False |
| enabled dims + prefix | 178 / 179 dims; over 25 seeded steps the first 46 / 47 entries are bitwise equal to the scan-disabled env; the A1 reset reads 0.27 − 0.3 on every sample |
| legacy checkpoint | An `env_config` without a `height_scan` key (pre-Phase 4) restores to 47 dims, and a 47-input `ActorCritic` state dict loads and runs |

### Contract unchanged
I recorded a 300-step seeded trajectory with random actions, resets included, using the `HEAD` versions of `env.py`/`config.py` and again with the modified files. The SHA-256 of all observations and rewards matches for both the flat (46-dim) and waypoint (47-dim) defaults. Existing checkpoints are not in this checkout (`logs/` is git-ignored), so loading was tested via the legacy-config test rather than with 3200/3800 directly.

### Existing regression suites
- `python -m unittest test_waypoints test_waypoint_viewer -v`: **13/13 OK**
- `python test_audit_fixes.py`: **all 8 checks PASS**

The subprocess `VecA1FlatEnv` (4 workers) with the scan enabled gives (4, 179) observations, all finite.

## 4. Profiling (single process on the development laptop, CPU only, MuJoCo 3.16, Python 3.12)

| Measurement | Time |
|---|---|
| `scan()`, A1 scene (18 geoms, 132 rays) | **0.18 ms** (0.9% of the 20 ms policy period) |
| `scan()`, +10 / +50 / +200 terrain boxes | 0.19 / 0.23 / 0.37 ms |
| `env.step`, waypoint mode, scan off → on | 0.39 → 0.60 ms per policy step |

The sensor is well within the real-time budget. For training throughput, though, it adds about 50% to the CPU cost of each env step, because physics is cheap here. If that matters, use `update_every = 2`. Each ray is a separate Python `mj_ray` call, because `mj_multiRay` only casts from a single origin point. A vectorized height-field lookup is the next optimization if Phase 5 terrains use height fields.

## 5. Network and checkpoint migration plan

The current `ActorCritic` is a plain MLP whose first layer takes `obs_dim` inputs. Enabling the scan changes the waypoint input from 47 to 179, so existing checkpoints cannot be loaded directly.

1. **Function-preserving warm start (recommended first):** copy the 3200 (or the Phase 3 iteration-2 winner) weights. Widen the first `Linear` of the actor and the critic from 47 to 179 inputs, copying the old columns and zero-initializing the 132 new ones. At step 0 the policy is then exactly the frozen navigation teacher, and the scan's influence is learned. Use a fresh optimizer and keep the action std from the checkpoint. This needs a small `expand_input_layer()` helper and a `--init_from` option in train or runner. **Implemented 8 Nov:** `widen_input_state_dict` in `policy.py`, used automatically by `OnPolicyRunner.init_weights_from` when the run's observation is wider than the checkpoint's. Enable it with `train.py --height_scan [--height_scan_update_every N] --init_from <47-dim ckpt>`. Verified: (a) a widened random network equals the old one for arbitrary scan inputs; (b) **3200 widened to 179 inputs, with the scan enabled, reproduces 3200's 150-step trajectory bit-for-bit**; (c) a scan-enabled checkpoint loads through `eval_waypoint_iter2.py` (env config restored → 179-dim env) and scores identically to 3200 (original 10/10, wide_left 4/10 on seeds 30000+). Tests: `test_iter2_tools.py`.
2. **Scan encoder (paper-style):** a small MLP (132 → 64 → 32) feeding the trunk, as in the original `ActorCriticRMA` scan encoder. This is cleaner for later student distillation, but it changes the architecture, so it should be a separate, labelled experiment.
3. **Sanity checks before Phase 5:** with the scan enabled on flat ground, the warm-started policy must reproduce the frozen teacher's waypoint completion (same seeds, same course) before any obstacle is introduced. That verifies the migration did not change behavior. Store `height_scan` in `env_config` (this happens automatically through `dataclasses.asdict`) so evaluation rebuilds the 179-dim env.

## 6. What remains before Phase 5

- [x] Phase 3 navigation gate (iteration 2): passed 9 Nov under the reduced 0.5–0.8 m/s specification (`waypoint_iter2.md` §5.2).
- [x] Input-layer expansion helper, a train/eval option to enable the scan, and the flat-ground equivalence check (§5.3): done 8 Nov; see §5.1.
- [x] Flat-ground training with the scan on: done 9 Nov, no regression against the 47-dim parent (§7).
- [ ] Optional scan noise and dropout, decided and recorded in the config.
- [x] A visual check (8 Nov): `viz_height_scan.py` draws the sample points at their hit heights over step, gap, ramp and mixed terrain presets. It has a live window, PNG and MP4 modes and a heatmap panel, and can be driven by the CPG gait or any checkpoint. Rendered checks: a step 0.4 m ahead reads h = −0.08 (the flat reading of −0.03 minus 5 cm); a gap with the robot yawed 25° appears as a diagonal band, confirming the grid turns with yaw. Commands are in `run_guide.md` §5.
- [ ] Phase 5 terrain: one low step or hurdle below the unvalidated 0.2–0.4 m jump range, with approach and landing waypoints and an obstacle-success metric, compared against the frozen flat policy and a no-scan baseline.

## 7. Flat-ground training with the scan (9 November)

One run, seed 42, 1,000 updates, warm-started from the Phase 3 policy `ws_random_rv1 @1400` (widened 47 → 179 inputs), random routes at full difficulty, commanded speed 0.5–0.8 m/s. Selection on seeds 30000+ (80 episodes per checkpoint) again swung widely between checkpoints (for example 0.94 at 200, 0.04 at 300, 0.90 at 400). The three best were confirmed on seeds 40000+ (320 episodes each, 0.5–0.8 m/s) next to the parent:

| Checkpoint | Overall | Original | Route suite | Min family | Heading failures | Timeouts | Falls |
|---|---:|---:|---:|---:|---:|---:|---:|
| Parent (no scan) `ws_random_rv1 @1400` | 0.99 | 40/40 | 278/280 | 0.97 | 0 | 0 | 2 |
| **Scan `@700`** | **0.99** | 40/40 | 276/280 | 0.95 | 4 | 0 | 0 |
| Scan `@900` | 0.95 | 38/40 | 265/280 | 0.91 | 1 | 14 | 0 |
| Scan `@200` | 0.95 | 40/40 | 265/280 | 0.84 | 11 | 3 | 1 |

**Result: no regression.** Scan `@700` (`logs/a1_waypoint_scan_flat_s42/20261109_211615/ckpt_000700.pt`) matches the parent within sampling noise; the 2-episode difference on the route suite is not significant. On flat ground the scan is nearly constant, so no improvement was expected; its value can only appear with terrain. This is development evidence on seeds 40000+, not a gate result: the reserved seeds 50000+ were spent on the Phase 3 gate. It is one training seed.

Use scan `@700` as the starting point for Phase 5.

Artifacts: `logs/a1_waypoint_scan_flat_s42/20261109_211615/`, `logs/waypoint_v2_validation/{scan_flat_select,scan_flat_confirm}`.
