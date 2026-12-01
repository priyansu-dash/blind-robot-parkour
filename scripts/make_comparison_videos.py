#!/usr/bin/env python3
"""Side-by-side comparison videos of several policies on the same episode.

Every panel replays an evaluation episode exactly: the environment is configured as in
eval_terrain.py (obstacle course) or eval_waypoint_iter2.py (flat route suite), and the episode is
seeded the same way, so a clip with seed s shows the same robot, speed command and outcome as row
s of that evaluation's episodes.csv. Rendering consumes no random numbers.

Each clip has a title card (what is compared, and optionally the measured rates over all seeds of
that cell), then the panels run together; a panel that finishes first holds its last frame with
the outcome until all are done.

    # one clip
    python scripts/make_comparison_videos.py terrain --type hurdle --level 5 --seed 40003 \
        --checkpoints A.pt B.pt --labels "Before" "After" --out media/cmp.mp4
    python scripts/make_comparison_videos.py waypoint --course wide_left --seed 40001 \
        --checkpoints A.pt B.pt --labels "Iteration 1" "Iteration 2" --out media/cmp.mp4

"cpg" in place of a checkpoint path runs the zero-residual CPG gait (configured from the next
real checkpoint in the list, as eval_terrain.py --cpg_reference does).
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import argparse
import copy
import math
import os
import random

import numpy as np

FONT_DIR = "/usr/share/fonts/truetype/dejavu"
PANEL_W, PANEL_H, HEAD, FOOT = 640, 480, 64, 48     # panel = 640 x 592 (multiple of 16)
FPS = 25
HOLD_S = 1.6
TITLE_S = 3.0

INK, MUTED, SURFACE = (15, 23, 42), (71, 85, 105), (248, 250, 252)
OUTCOME_COLOR = {"SUCCESS": (22, 130, 60), "CROSSED": (22, 130, 60), "FALL": (200, 40, 40),
                 "TIMEOUT": (190, 120, 0), "HEADING LIMIT": (190, 120, 0), "NOT CROSSED": (200, 40, 40)}


def font(size, bold=False):
    from PIL import ImageFont
    try:
        return ImageFont.truetype(os.path.join(FONT_DIR, "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), size)
    except OSError:
        return ImageFont.load_default()


# --------------------------------------------------------------------------- environments

def make_terrain_env(ckpt_path, kind, level, cmd_range, cpg_config_from=None):
    """Same configuration as eval_terrain.evaluate_job."""
    import torch
    from eval_waypoint_iter2 import _load
    from a1_parkour_mujoco.env import A1FlatEnv
    from a1_parkour_mujoco.policy import ActorCritic
    cpg = ckpt_path == "cpg"
    ckpt, cfg = _load(cpg_config_from if cpg else ckpt_path, cmd_range)
    t = cfg.terrain
    t.enabled, t.fixed_type, t.fixed_level, t.curriculum = True, kind, level, False
    t.stall_terminate = False
    cfg.waypoint.points = tuple(map(tuple, t.goals))
    env = A1FlatEnv(copy.deepcopy(cfg))
    policy = None
    if not cpg:
        policy = ActorCritic(env.observation_space_dim, env.action_space_dim, **ckpt["policy_config"])
        policy.load_state_dict(ckpt["actor_critic"])
        policy.eval()
    return env, policy


class _SkillPadded:
    """A --skill_obs policy on the flat route courses (terrain off): appends the constant
    flat-ground skill input, as eval_waypoint_iter2 does (flat_skill_pad)."""

    def __init__(self, policy, pad):
        import torch
        self.policy, self.pad = policy, torch.from_numpy(pad.astype(np.float32)).unsqueeze(0)

    def act_inference(self, x):
        import torch
        return self.policy.act_inference(torch.cat([x, self.pad.expand(x.shape[0], -1)], dim=1))


def make_waypoint_env(ckpt_path, points, cmd_range, cpg_config_from=None):
    """Same configuration as eval_waypoint_iter2.evaluate_job (no noise or pushes)."""
    from eval_waypoint_iter2 import _load, flat_skill_pad
    from a1_parkour_mujoco.env import A1FlatEnv
    from a1_parkour_mujoco.policy import ActorCritic
    cpg = ckpt_path == "cpg"
    ckpt, cfg = _load(cpg_config_from if cpg else ckpt_path, cmd_range)
    cfg.waypoint.points = tuple(map(tuple, points))
    env = A1FlatEnv(copy.deepcopy(cfg))
    policy = None
    if not cpg:
        pad = flat_skill_pad(ckpt, cfg, env.observation_space_dim)
        n_in = env.observation_space_dim + (0 if pad is None else len(pad))
        policy = ActorCritic(n_in, env.action_space_dim, **ckpt["policy_config"])
        policy.load_state_dict(ckpt["actor_critic"])
        policy.eval()
        if pad is not None:
            policy = _SkillPadded(policy, pad)
    return env, policy


# --------------------------------------------------------------------------- one panel

def minimap(env, trail, size=176):
    """Top-down route map: goals (orange, green when reached) and the base trail (blue)."""
    from PIL import Image, ImageDraw
    pts = np.asarray(env.cfg.waypoint.points, dtype=float)
    allp = np.vstack([pts, np.asarray(trail), [[0.0, 0.0]]])
    lo, hi = allp.min(0) - 0.6, allp.max(0) + 0.6
    span = max(hi - lo)
    c = (lo + hi) / 2
    lo, hi = c - span / 2, c + span / 2
    img = Image.new("RGB", (size, size), (255, 255, 255))
    d = ImageDraw.Draw(img)

    def px(p):
        return ((p[0] - lo[0]) / span * (size - 1), (hi[1] - p[1]) / span * (size - 1))

    d.line([px((0, 0))] + [px(p) for p in pts], fill=(170, 180, 195), width=1)
    r = env.cfg.waypoint.acceptance_radius / span * size
    for i, p in enumerate(pts):
        x, y = px(p)
        col = (22, 163, 74) if i < env._waypoint_index else (234, 88, 12)
        d.ellipse((x - r, y - r, x + r, y + r), outline=col, width=2)
    if len(trail) > 1:
        d.line([px(p) for p in trail], fill=(37, 99, 235), width=2)
    x, y = px(trail[-1])
    d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(29, 78, 216))
    d.rectangle((0, 0, size - 1, size - 1), outline=(150, 160, 175))
    return img


class Panel:
    def __init__(self, env, policy, label, sublabel, mode, seed, cam_view):
        import mujoco
        import torch
        self.env, self.policy, self.label, self.sublabel, self.mode = env, policy, label, sublabel, mode
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)     # as in the evaluators
        self.obs = env.reset()
        env.model.vis.global_.offwidth = max(env.model.vis.global_.offwidth, PANEL_W)
        env.model.vis.global_.offheight = max(env.model.vis.global_.offheight, PANEL_H)
        self.renderer = mujoco.Renderer(env.model, height=PANEL_H, width=PANEL_W, max_geom=3000)
        self.cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(self.cam)
        self.cam.distance, self.cam.azimuth, self.cam.elevation = cam_view
        self.done, self.outcome, self.steps = False, None, 0
        self.trail = [tuple(env._get_base_pos()[:2])]
        self.cmd = float(env._cmd_vel_x)
        if mode == "terrain":
            t = env.cfg.terrain
            self.landing_x = t.obstacle_x + t.promote_margin
            # The landing box (a raised step, or the far side of a gap) shares the floor material and
            # is invisible in renders; tint it. Rendering only: contact and physics are unchanged.
            gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "terrain_landing")
            if gid >= 0:
                env.model.geom_matid[gid] = -1
                env.model.geom_rgba[gid] = (0.62, 0.52, 0.40, 1.0)

    def step(self, n):
        import torch
        for _ in range(n):
            if self.done:
                return
            if self.policy is None:
                action = np.zeros(12)
            else:
                with torch.inference_mode():
                    action = self.policy.act_inference(torch.from_numpy(self.obs).unsqueeze(0))[0].numpy()
            self.obs, _, done, info = self.env.step(action)
            self.steps += 1
            self.trail.append(tuple(self.env._get_base_pos()[:2]))
            if done or self.steps >= self.env.max_steps:
                self.done = True
                self.outcome = ("FALL" if info.get("fell") else "HEADING LIMIT" if info.get("yaw_fail")
                                else "SUCCESS" if info.get("success") else "TIMEOUT")
                if self.mode == "terrain" and self.outcome != "SUCCESS":
                    crossed = self.env._terrain.max_x >= self.landing_x
                    self.outcome += " (crossed)" if crossed else ""

    def frame(self):
        import mujoco
        from PIL import Image, ImageDraw
        env = self.env
        base = env._get_base_pos()
        self.cam.lookat[:] = [base[0] + (0.3 if self.mode == "terrain" else 0.0), base[1], 0.25]
        self.renderer.update_scene(env.data, camera=self.cam)
        if self.mode == "waypoint":
            scene = self.renderer.scene
            for i, p in enumerate(env.cfg.waypoint.points):
                if scene.ngeom >= scene.maxgeom:
                    break
                col = [.1, .8, .3, 1.] if i < env._waypoint_index else [1., .4, .05, 1.]
                mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                                    np.array([.07] * 3), np.array([*p, .07]), np.eye(3).ravel(),
                                    np.array(col, dtype=np.float32))
                scene.ngeom += 1
        img = Image.new("RGB", (PANEL_W, HEAD + PANEL_H + FOOT), SURFACE)
        img.paste(Image.fromarray(self.renderer.render()), (0, HEAD))
        d = ImageDraw.Draw(img)
        d.text((14, 8), self.label, fill=INK, font=font(22, True))
        d.text((14, 38), self.sublabel, fill=MUTED, font=font(15))
        if self.mode == "waypoint":
            img.paste(minimap(env, self.trail), (PANEL_W - 186, HEAD + 10))
        t = self.steps * env.policy_dt
        status = (f"t = {t:4.1f} s   command {self.cmd:.2f} m/s   goals {env._waypoint_index}/"
                  f"{len(env.cfg.waypoint.points)}")
        if self.mode == "terrain":
            status += f"   x = {base[0]:.2f} m"
        d.text((14, HEAD + PANEL_H + 14), status, fill=MUTED, font=font(16))
        if self.done:
            key = self.outcome.split(" (")[0]
            col = (22, 130, 60) if "crossed" in self.outcome else OUTCOME_COLOR.get(key, INK)
            f = font(34, True)
            w = d.textlength(self.outcome, font=f)
            x0, y0 = (PANEL_W - w) / 2 - 18, HEAD + 18
            d.rounded_rectangle((x0, y0, x0 + w + 36, y0 + 54), radius=10, fill=(255, 255, 255), outline=col, width=4)
            d.text((x0 + 18, y0 + 7), self.outcome, fill=col, font=f)
        return img

    def close(self):
        self.renderer.close()
        self.env.close()


# --------------------------------------------------------------------------- clip assembly

def title_card(width, height, title, lines):
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (width, height), SURFACE)
    d = ImageDraw.Draw(img)
    d.text((60, height * 0.28), title, fill=INK, font=font(44, True))
    y = height * 0.28 + 80
    for line in lines:
        d.text((60, y), line, fill=MUTED, font=font(26))
        y += 44
    return img


def run_clip(panels, title, lines, writer):
    from PIL import Image
    width = PANEL_W * len(panels)
    height = HEAD + PANEL_H + FOOT
    card = np.asarray(title_card(width, height, title, lines))
    for _ in range(int(TITLE_S * FPS)):
        writer.append_data(card)
    every = max(1, int(round(1.0 / (FPS * panels[0].env.policy_dt))))
    hold = 0
    while True:
        img = Image.new("RGB", (width, height), SURFACE)
        for i, p in enumerate(panels):
            img.paste(p.frame(), (i * PANEL_W, 0))
        writer.append_data(np.asarray(img))
        if all(p.done for p in panels):
            hold += 1
            if hold >= int(HOLD_S * FPS):
                break
        for p in panels:
            p.step(every)
    return [p.outcome for p in panels]


def build_panels(args, checkpoints, labels, sublabels):
    real = [c for c in checkpoints if c != "cpg"]
    panels = []
    for ckpt, label, sub in zip(checkpoints, labels, sublabels):
        if args.mode == "terrain":
            env, pol = make_terrain_env(ckpt, args.type, args.level, args.cmd_range, real[0] if real else None)
            view = (2.4, 100, -14)
        else:
            from eval_waypoint_iter2 import validation_courses
            env, pol = make_waypoint_env(ckpt, validation_courses()[args.course][1], args.cmd_range,
                                         real[0] if real else None)
            view = (2.6, 135, -25)
        panels.append(Panel(env, pol, label, sub, args.mode, args.seed, view))
    return panels


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("terrain", "waypoint"))
    ap.add_argument("--type", choices=("flat", "hurdle", "step", "gap"), default="hurdle")
    ap.add_argument("--level", type=int, default=0)
    ap.add_argument("--course", default="original", help="waypoint mode: validation course name")
    ap.add_argument("--seed", type=int, default=40000)
    ap.add_argument("--cmd_range", type=float, nargs=2, default=[0.5, 0.8])
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--sublabels", nargs="+", default=None)
    ap.add_argument("--title", default=None)
    ap.add_argument("--lines", nargs="*", default=[], help="extra title-card lines")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if len(args.labels) != len(args.checkpoints):
        ap.error("one label per checkpoint")
    subs = args.sublabels or [""] * len(args.checkpoints)
    import imageio.v2 as imageio
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    panels = build_panels(args, args.checkpoints, args.labels, subs)
    if args.mode == "terrain":
        from a1_parkour_mujoco.terrain import obstacle_size
        size = obstacle_size(panels[0].env.cfg.terrain, args.type, args.level)
        what = f"{args.type} level {args.level} ({size * 100:.0f} cm)" if args.type != "flat" else "flat ground"
    else:
        what = f"course '{args.course}'"
    title = args.title or f"{what}, seed {args.seed}"
    writer = imageio.get_writer(args.out, fps=FPS, codec="libx264", pixelformat="yuv420p", quality=8)
    try:
        outcomes = run_clip(panels, title, args.lines, writer)
    finally:
        writer.close()
        for p in panels:
            p.close()
    print(f"wrote {args.out}: " + ", ".join(f"{l} = {o}" for l, o in zip(args.labels, outcomes)))


if __name__ == "__main__":
    main()
