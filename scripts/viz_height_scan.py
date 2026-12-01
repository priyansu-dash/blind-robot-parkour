#!/usr/bin/env python3
"""Phase 4 visualization: show the terrain height scan on the A1 over simple test terrain.

Each of the 132 scan points is drawn where its ray hit the terrain. Colors show the measured
terrain height (world z): white = floor level, red = raised (up to 8 cm = full red), blue = below
the floor, magenta = no hit (the observation then holds the fill value +1). Video and PNG output add
a 12x11 heatmap panel of the same grid (forward is up) with the min/max of the observation values
h = clip(base_z - 0.3 - terrain_z, -1, 1). h is relative to the body height (the paper's
convention), so on flat ground it moves as the body bobs; the colors do not.

Terrain presets (placed along +x; the course is (2,0) -> (4,0) -> (6,0)). They are kept low
because no policy has been trained on terrain yet:
  flat   no obstacles
  step   5 cm platform, x = 1.5 .. 2.5 m
  gap    5 cm raised plates with a 30 cm gap at x = 1.8 .. 2.1 m
  ramp   ~6 deg ramp up to a 5 cm plateau, then down
  mixed  step, ramp and gap in sequence

Examples:
  python scripts/viz_height_scan.py --terrain mixed                                    # live window, CPG gait
  python scripts/viz_height_scan.py --terrain mixed --checkpoint <ckpt.pt>             # a policy drives
  python scripts/viz_height_scan.py --terrain mixed --record scan.mp4 --duration 15    # offscreen MP4
  python scripts/viz_height_scan.py --terrain step --static --x 1.0 --png scan.png     # still frame
  python scripts/viz_height_scan.py --course hurdle --level 5 --checkpoint <ckpt.pt>   # Phase 5 obstacle
  python scripts/viz_height_scan.py --course mixed --level 5 --checkpoint <ckpt.pt>    # hurdle, step, gap in turn
A 47-input checkpoint is widened with zero scan weights, so it behaves exactly as trained.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import argparse
import math
import os
import re
import tempfile
import time

import numpy as np
import torch

TERRAIN_COLOR = "0.62 0.52 0.40 1"
MIXED_SEQUENCE = ("hurdle", "step", "gap")


def _box(name, x, y, z, sx, sy, sz, euler=None):
    e = f' euler="{euler}"' if euler else ""
    return (f'<geom name="{name}" type="box" pos="{x} {y} {z}" size="{sx} {sy} {sz}"{e} '
            f'rgba="{TERRAIN_COLOR}"/>')


def _ramp(prefix, x0, length=0.5, height=0.05, plateau=0.6, width=1.5):
    """Up-ramp, plateau, down-ramp starting at x0. Ramps are thin tilted boxes."""
    ang = math.atan2(height, length)
    hyp = math.hypot(length, height)
    t = 0.02
    zc = height / 2 - t * math.cos(ang)
    xs = [x0 + length / 2, x0 + length + plateau + length / 2]
    return "".join([
        _box(f"{prefix}_up", xs[0], 0, zc, hyp / 2, width, t, euler=f"0 {-ang:.5f} 0"),
        _box(f"{prefix}_top", x0 + length + plateau / 2, 0, height / 2, plateau / 2, width, height / 2),
        _box(f"{prefix}_down", xs[1], 0, zc, hyp / 2, width, t, euler=f"0 {ang:.5f} 0"),
    ])


def terrain_xml(name):
    h = 0.05
    if name == "flat":
        return ""
    if name == "step":
        return _box("t_step", 2.0, 0, h / 2, 0.5, 1.5, h / 2)
    if name == "gap":
        return (_box("t_plate_a", 1.2, 0, h / 2, 0.6, 1.5, h / 2) +
                _box("t_plate_b", 3.6, 0, h / 2, 1.5, 1.5, h / 2))
    if name == "ramp":
        return _ramp("t_ramp", 1.5)
    if name == "mixed":
        return (_box("t_step", 1.6, 0, h / 2, 0.35, 1.5, h / 2) +
                _ramp("t_ramp", 2.6) +
                _box("t_plate_a", 4.8, 0, h / 2, 0.3, 1.5, h / 2) +
                _box("t_plate_b", 5.75, 0, h / 2, 0.45, 1.5, h / 2))
    raise ValueError(name)


def build_model_file(base_xml, terrain):
    """Write a copy of the A1 XML with terrain geoms inserted after the floor."""
    with open(base_xml) as f:
        xml = f.read()
    floor = re.search(r'<geom name="floor"[^>]*/>', xml)
    if floor is None:
        raise RuntimeError("floor geom not found in model XML")
    xml = xml[:floor.end()] + terrain_xml(terrain) + xml[floor.end():]
    out_dir = tempfile.mkdtemp(prefix="a1_scan_viz_")
    path = os.path.join(out_dir, f"a1_{terrain}.xml")
    with open(path, "w") as f:
        f.write(xml)
    return path


def color_for(terrain_z, valid):
    if not valid:
        return [1.0, 0.0, 1.0, 1.0]
    t = float(np.clip(terrain_z / 0.08, -1.0, 1.0))         # >0: above the floor
    if t >= 0:
        return [1.0, 1.0 - t, 1.0 - t, 1.0]
    return [1.0 + t, 1.0 + t, 1.0, 1.0]


def add_scan_markers(scene, env):
    import mujoco
    sc = env._height_scanner
    base = env._get_base_pos()
    yaw = env._get_roll_pitch_yaw()[2]
    xy = sc.sample_points_world(base, yaw)
    if sc._cache is None:
        sc.observe(env.data, base, yaw, env._episode_steps)
    miss_z = base[2] - sc.cfg.ref_offset - 1.0
    for i in range(sc.num_points):
        if scene.ngeom >= scene.maxgeom:
            break
        z = sc.last_terrain_z[i] if sc.last_valid[i] else miss_z
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.array([0.018, 0, 0]), np.array([xy[i, 0], xy[i, 1], z + 0.012]),
                            np.eye(3).ravel(), np.array(color_for(z, sc.last_valid[i]), dtype=np.float32))
        scene.ngeom += 1


def heatmap_panel(env, size):
    from PIL import Image, ImageDraw
    sc = env._height_scanner
    nx, ny = sc.grid_shape
    h = sc._cache if sc._cache is not None else np.zeros(sc.num_points)
    grid = sc.last_terrain_z.reshape(nx, ny)
    valid = sc.last_valid.reshape(nx, ny)
    w, H = size
    img = Image.new("RGB", (w, H), (245, 245, 245))
    d = ImageDraw.Draw(img)
    cell = min((w - 40) // ny, (H - 90) // nx)
    ox, oy = (w - cell * ny) // 2, 50
    d.text((10, 8), "height scan (forward = up)", fill=(20, 20, 20))
    d.text((10, 24), f"observation h: min {h.min():+.3f}  max {h.max():+.3f}", fill=(60, 60, 60))
    for ix in range(nx):
        for iy in range(ny):
            r, g, b, _ = color_for(grid[ix, iy], valid[ix, iy])
            # row 0 at the top = farthest forward; robot's left (+y) on the left
            px, py = ox + (ny - 1 - iy) * cell, oy + (nx - 1 - ix) * cell
            d.rectangle([px, py, px + cell - 1, py + cell - 1],
                        fill=(int(r * 255), int(g * 255), int(b * 255)), outline=(180, 180, 180))
    # robot base marker: x = 0 lies between grid rows x = -0.15 and x = 0.0
    xs = np.asarray(sc.cfg.x_points)
    ix0 = int(np.argmin(np.abs(xs)))
    cy = oy + (nx - 1 - ix0) * cell + cell // 2
    cx = ox + (ny // 2) * cell + cell // 2
    d.polygon([(cx, cy - 8), (cx - 6, cy + 6), (cx + 6, cy + 6)], fill=(20, 20, 20))
    d.text((10, H - 30), "terrain height: white floor, red raised (8 cm+), blue below, magenta no hit",
           fill=(60, 60, 60))
    return img


def make_env_and_policy(args):
    from a1_parkour_mujoco.config import A1EnvConfig, apply_config_dict
    from a1_parkour_mujoco.env import A1FlatEnv
    from a1_parkour_mujoco.policy import ActorCritic, widen_input_state_dict
    cfg = A1EnvConfig()
    ckpt = None
    if args.checkpoint:
        from a1_parkour_mujoco.switch_policy import resolve_checkpoint
        ckpt = torch.load(resolve_checkpoint(args.checkpoint), map_location="cpu", weights_only=True)
        apply_config_dict(cfg, ckpt.get("env_config", {}))
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg.waypoint.enabled = True
    cfg.waypoint.route.enabled = False
    if args.course:
        # Phase 5 training terrain at a fixed level (terrain.py), on its straight obstacle course.
        cfg.model_path = os.path.join(here, "assets", "a1", "a1.xml")
        cfg.terrain.enabled = True
        # "mixed": hurdle, step and gap in turn, one obstacle per episode (see MIXED_SEQUENCE)
        cfg.terrain.fixed_type = MIXED_SEQUENCE[0] if args.course == "mixed" else args.course
        cfg.terrain.fixed_level = args.level
        cfg.terrain.curriculum = False
        if args.swing_per_leg:
            cfg.terrain.swing_boost = True
            cfg.terrain.swing_per_leg = True
        if args.front_brace is not None:
            cfg.terrain.front_brace = args.front_brace
        cfg.waypoint.points = cfg.terrain.goals
    else:
        cfg.terrain.enabled = False
        cfg.model_path = build_model_file(os.path.join(here, "assets", "a1", "a1.xml"), args.terrain)
        cfg.waypoint.points = ((2.0, 0.0), (4.0, 0.0), (6.0, 0.0))
    cfg.height_scan.enabled = True
    cfg.command.sprint_frac = 0.0
    cfg.command.speed_gate_start = 0.0
    if getattr(args, "cmd_vel", None) is not None:
        cfg.command.lin_vel_x_range = (args.cmd_vel, args.cmd_vel)
        cfg.command.level_top = 0.0
    cfg.obs.add_noise = False
    cfg.domain_rand.push_robots = False
    cfg.domain_rand.randomize_friction = False
    cfg.domain_rand.randomize_base_mass = False
    cfg.domain_rand.randomize_motor_strength = False
    cfg.env.episode_length_s = max(cfg.env.episode_length_s, args.duration + 1.0)
    if getattr(args, "prior_params", None) is not None:
        t = cfg.terrain
        t.takeoff_prior = True
        (t.prior_lead, t.prior_duration, t.prior_hind_delay, t.prior_crouch, t.prior_push_front,
         t.prior_push_hind, t.prior_hip) = args.prior_params
        t.prior_types = ("hurdle", "step", "gap")
    np.random.seed(args.seed)
    env = A1FlatEnv(cfg)
    if getattr(cfg.terrain, "takeoff_prior", False):
        default = 1.0 if getattr(args, "prior_params", None) is not None else ((ckpt or {}).get("prior_weight") or 0.0)
        w = args.prior_weight if args.prior_weight is not None else default
        env.set_runtime(prior_weight=float(w))
    if (ckpt or {}).get("cpg_fade_w") is not None:       # segment E: replay the fade weight
        env.set_runtime(cpg_fade_w=float(ckpt["cpg_fade_w"]))
    policy = None
    if ckpt is not None:
        from a1_parkour_mujoco.switch_policy import build_policy
        policy = build_policy(args.checkpoint, env.observation_space_dim, env.action_space_dim, widen=True)
        policy.eval()
    return env, policy


def place_static(env, x, yaw_deg):
    import mujoco
    env.data.qpos[0] = x
    env.data.qpos[1] = 0.0
    yaw = math.radians(yaw_deg)
    env.data.qpos[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    env.data.qvel[:] = 0
    mujoco.mj_forward(env.model, env.data)
    env._height_scanner.reset()


def act(env, policy, obs):
    if policy is None:
        return np.zeros(env.action_space_dim)          # zero residual: the nominal CPG gait
    with torch.no_grad():
        return policy.act_inference(torch.from_numpy(obs)[None])[0].numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--terrain", choices=("flat", "step", "gap", "ramp", "mixed"), default="mixed")
    ap.add_argument("--course", choices=("flat", "hurdle", "step", "gap", "mixed"), default=None,
                    help="Phase 5 training obstacle (overrides --terrain); size set by --level. "
                         "'mixed' runs hurdle, step, gap in turn and repeats until --duration")
    ap.add_argument("--level", type=int, default=0,
                    help="obstacle level 0-9: hurdle 3-20 cm, step 2-20 cm, gap 5-40 cm")
    ap.add_argument("--checkpoint", default=None, help="policy to drive the robot (default: CPG gait)")
    ap.add_argument("--swing_per_leg", action="store_true",
                    help="--course only: per-leg lift-then-reach swing (implies swing_boost)")
    ap.add_argument("--front_brace", type=float, default=None,
                    help="--course only: override terrain.front_brace [rad]")
    ap.add_argument("--static", action="store_true", help="freeze the robot at --x / --yaw (no physics)")
    ap.add_argument("--x", type=float, default=1.0, help="static base x [m]")
    ap.add_argument("--yaw", type=float, default=0.0, help="static yaw [deg]")
    ap.add_argument("--record", default=None, help="write an MP4 instead of opening a window")
    ap.add_argument("--png", default=None, help="write a single PNG frame instead of opening a window")
    ap.add_argument("--duration", type=float, default=12.0, help="seconds of simulated time")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cmd_vel", type=float, default=None, help="hold the speed command at this value [m/s]")
    ap.add_argument("--prior_params", type=float, nargs=7, default=None,
                    metavar=("LEAD", "DUR", "HIND_DELAY", "CROUCH", "PUSH_F", "PUSH_H", "HIP"),
                    help="add the take-off prior with these parameters (as train.py --takeoff_prior) to any "
                         "policy, at weight 1 unless --prior_weight is given (to watch search results)")
    ap.add_argument("--prior_weight", type=float, default=None,
                    help="take-off prior weight (default: the checkpoint's own; 0 = without the prior)")
    args = ap.parse_args()

    import mujoco
    env, policy = make_env_and_policy(args)
    obs = env.reset()
    if args.static:
        place_static(env, args.x, args.yaw)
        obs = env._compute_obs()
    print(f"terrain={(args.course + " level " + str(args.level)) if args.course else args.terrain}  obs_dim={env.observation_space_dim}  "
          f"driver={'checkpoint' if policy is not None else 'CPG gait'}  static={args.static}")

    mixed = args.course == "mixed"
    tally = {}
    episode = [0]

    def advance():
        nonlocal obs
        if args.static:
            return False
        obs, _, done, info = env.step(act(env, policy, obs))
        if done:
            outcome = ("success" if info["success"] else "fall" if info["fell"]
                       else "heading" if info["yaw_fail"] else "timeout")
            kind = env.cfg.terrain.fixed_type if args.course else args.terrain
            print(f"episode ended ({kind}): {outcome} after {env._episode_steps * env.policy_dt:.1f} s")
            if mixed:
                ok, n = tally.get(kind, (0, 0))
                tally[kind] = (ok + (outcome == "success"), n + 1)
                print("  so far: " + ", ".join(f"{k} {a}/{b}" for k, (a, b) in tally.items()))
                episode[0] += 1
                env.cfg.terrain.fixed_type = MIXED_SEQUENCE[episode[0] % len(MIXED_SEQUENCE)]
                obs = env.reset()
                return False          # keep going on the next obstacle
        return done

    if args.record or args.png:
        out_dir = os.path.dirname(args.record or args.png)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        from PIL import Image
        W, H, PANEL = 800, 608, 368      # 1168 x 608: multiples of 16 for H.264
        env.model.vis.global_.offwidth = max(env.model.vis.global_.offwidth, W)
        env.model.vis.global_.offheight = max(env.model.vis.global_.offheight, H)
        renderer = mujoco.Renderer(env.model, height=H, width=W, max_geom=3000)
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        cam.distance, cam.azimuth, cam.elevation = 2.2, 140, -30

        def frame():
            cam.lookat[:] = env._get_base_pos()
            renderer.update_scene(env.data, camera=cam)
            add_scan_markers(renderer.scene, env)
            img = Image.new("RGB", (W + PANEL, H), (255, 255, 255))
            img.paste(Image.fromarray(renderer.render()), (0, 0))
            img.paste(heatmap_panel(env, (PANEL, H)), (W, 0))
            return img

        if args.png:
            for _ in range(int(0 if args.static else args.duration / env.policy_dt)):
                if advance():
                    break
            frame().save(args.png)
            print(f"wrote {args.png}")
            return
        import imageio.v2 as imageio
        writer = imageio.get_writer(args.record, fps=args.fps, codec="libx264", pixelformat="yuv420p")
        every = max(1, int(round(1.0 / (args.fps * env.policy_dt))))
        steps = int(args.duration / env.policy_dt)
        for t in range(steps):
            if t % every == 0:
                writer.append_data(np.asarray(frame()))
            if advance():
                writer.append_data(np.asarray(frame()))
                break
        writer.close()
        print(f"wrote {args.record}")
        return

    import mujoco.viewer
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 2.2, 140, -30
        done = False
        while viewer.is_running():
            start = time.time()
            if not done:
                done = advance()
            viewer.cam.lookat[:] = env._get_base_pos()
            viewer.user_scn.ngeom = 0
            add_scan_markers(viewer.user_scn, env)
            viewer.sync()
            time.sleep(max(0.0, env.policy_dt - (time.time() - start)))


if __name__ == "__main__":
    main()
