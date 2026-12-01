#!/usr/bin/env python3
"""Phase 3 iteration 2: frozen validation suite for waypoint checkpoints. No training.

Validation courses are fixed here and are never sampled during training (training routes come
from the global NumPy stream at reset; these come from a separate, fixed generator).

Seeds
-----
* Validation episodes use per-episode seeds 30000 + j (development evidence).
* Seeds 50000+ are RESERVED for the final gate test and must not be used for selection.
* The iteration-1 audit used 10000+; those are already development evidence.

Usage
-----
python scripts/eval_waypoint_iter2.py --runs logs/a1_waypoint_v2_* --episodes 10 --out logs/waypoint_v2_validation
python scripts/eval_waypoint_iter2.py --checkpoints path/a.pt path/b.pt --episodes 10 --out ...
python scripts/eval_waypoint_iter2.py --cpg_reference path/any_waypoint_ckpt.pt ...   # zero-residual baseline
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import argparse
import copy
import csv
import glob
import json
import math
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

VAL_SEED_BASE = 30000
FINAL_TEST_SEED_BASE = 50000   # reserved; do not use for selection
RANDOM_VAL_GENERATOR_SEED = 777
N_RANDOM_VAL_COURSES = 10
RANDOM_VAL_OFFSET_BOUND = 1.2
STANDARD_CMD_RANGE = (0.4, 0.8)   # the task specification all default-labelled results use


def rotate(points, deg):
    a = math.radians(deg)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return tuple(map(tuple, (np.asarray(points) @ rot.T).round(6).tolist()))


ORIGINAL = ((2.0, 0.0), (4.0, 0.5), (6.0, 0.0))


def validation_courses():
    """Frozen suite: name -> (family, points)."""
    from a1_parkour_mujoco.config import RouteSamplingConfig
    from a1_parkour_mujoco.routes import sample_route
    courses = {
        "original": ("original", ORIGINAL),
        "mirror": ("gentle", ((2.0, 0.0), (4.0, -0.5), (6.0, 0.0))),
        "left30": ("bearing", rotate(ORIGINAL, 30)),
        "right30": ("bearing", rotate(ORIGINAL, -30)),
        "wide_left": ("wide", ((2.0, 0.0), (4.0, 1.2), (6.0, 0.0))),
        "wide_right": ("wide", ((2.0, 0.0), (4.0, -1.2), (6.0, 0.0))),
    }
    rc = RouteSamplingConfig(enabled=True)
    rng = np.random.default_rng(RANDOM_VAL_GENERATOR_SEED)
    for k in range(N_RANDOM_VAL_COURSES):
        pts = sample_route(rng, rc, 1.0, np.zeros(2), 0.0, 20.0, offset_bound=RANDOM_VAL_OFFSET_BOUND)
        courses[f"random{k:02d}"] = ("random", tuple(map(tuple, pts.round(4).tolist())))
    return courses


def wilson(k, n):
    if n == 0:
        return [0.0, 1.0]
    z = 1.959963984540054
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [c - r, c + r]


def _load(path, cmd_range=None, noise_push=False, train_cmd=False):
    """Restore a checkpoint's env config and apply the evaluation specification.

    The commanded speed range comes from the evaluation, never from the checkpoint: a policy
    trained with --cmd_range is scored at the standard range unless --cmd_range is passed here too.
    """
    import torch
    from a1_parkour_mujoco.config import A1EnvConfig, apply_config_dict
    from a1_parkour_mujoco.switch_policy import resolve_checkpoint
    ckpt = torch.load(resolve_checkpoint(path), map_location="cpu", weights_only=True)
    cfg = apply_config_dict(A1EnvConfig(), ckpt["env_config"])
    cfg.waypoint.enabled = True
    cfg.waypoint.route.enabled = False      # fixed validation courses only
    cfg.terrain.enabled = False             # the route suite is flat ground; eval_terrain.py covers obstacles
    cfg.command.lin_vel_x_range = tuple(cmd_range) if cmd_range else STANDARD_CMD_RANGE
    # Segment B training-only command extensions are off in evaluation unless train_cmd keeps the
    # level-tied obstacle commands (eval_terrain.py --level_cmd). Sprint episodes are always off.
    if not train_cmd:
        cfg.command.level_top = 0.0
    cfg.command.sprint_frac = 0.0
    cfg.command.speed_gate_start = 0.0
    cfg.obs.add_noise = bool(noise_push)
    cfg.domain_rand.push_robots = bool(noise_push)
    return ckpt, cfg


class IsolatedCommands:
    """Give a noisy run the same speed commands as the noise-free run with the same seed.

    Commands, observation noise and pushes share NumPy's global stream, so noise draws would change
    every command after the first and confound any comparison. The first command of an episode is
    drawn normally (noise is drawn after it); later ones continue from a private copy of that stream.
    """

    def __init__(self, env):
        self.env = env
        self.draw_first = env._resample_command
        self.private = None
        env._resample_command = self.resample

    def new_episode(self):
        self.private = None

    def resample(self):
        if self.private is None:
            self.draw_first()
            self.private = np.random.RandomState()
            self.private.set_state(np.random.get_state())
        else:
            self.env._cmd_vel_x = self.private.uniform(*self.env.cfg.command.lin_vel_x_range)


def checkpoint_labels(paths):
    """Map each checkpoint to a label. Labels must be unique, because episodes are grouped by label.

    The short form is experiment/ckpt. Checkpoints that would share one (several runs of the same
    experiment) are labelled by their full path instead.
    """
    def short(p):
        parts = Path(p).parts
        return f"{parts[-3]}/{Path(p).stem}" if len(parts) >= 3 else Path(p).stem
    names = [short(p) for p in paths]
    return {p: name if names.count(name) == 1 else str(Path(p).with_suffix(""))
            for p, name in zip(paths, names)}


SKILL_WALK = np.array([1.0, 0.0, 0.0, 0.0, 0.0])


def flat_skill_pad(ckpt, cfg, env_dim):
    """Constant obstacle-skill input for a terrain policy trained with terrain.skill_obs.

    The route suite runs with the terrain off, so the environment does not append the 5-value skill
    input. On flat ground, away from any obstacle, that input is always the 'walk' one-hot with zero
    distance and size (env._skill_vector), so it is appended here as a constant. Returns None when
    the checkpoint does not use the skill input.
    """
    n_in = int(ckpt["actor_critic"]["actor.0.weight"].shape[1])
    if n_in == env_dim:
        return None
    if n_in == env_dim + len(SKILL_WALK) and getattr(cfg.terrain, "skill_obs", False):
        return SKILL_WALK.copy()
    raise RuntimeError(f"checkpoint expects {n_in} inputs, the flat route environment gives {env_dim}")


def evaluate_job(job):
    """One (checkpoint, course) pair -> list of episode records."""
    import torch
    torch.set_num_threads(1)
    from a1_parkour_mujoco.env import A1FlatEnv
    from a1_parkour_mujoco.policy import ActorCritic
    ckpt, cfg = _load(job["checkpoint"], job.get("cmd_range"), job.get("noise_push", False))
    cfg.waypoint.points = tuple(map(tuple, job["points"]))
    env = A1FlatEnv(copy.deepcopy(cfg))
    commands = IsolatedCommands(env) if job.get("noise_push") else None
    policy, skill_pad = None, None
    if not job["cpg"]:
        skill_pad = flat_skill_pad(ckpt, cfg, env.observation_space_dim)
        n_in = env.observation_space_dim + (0 if skill_pad is None else len(skill_pad))
        from a1_parkour_mujoco.switch_policy import build_policy
        policy = build_policy(job["checkpoint"], n_in, env.action_space_dim)
    records = []
    for j in range(job["episodes"]):
        seed = job["seed_base"] + j
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if commands is not None:
            commands.new_episode()
        obs = env.reset()
        path_len, xte, hdg, sat, clipped = 0.0, [], [], [], 0
        terminal, info, step = None, {}, 0
        for step in range(env.max_steps):
            prev = env._get_base_pos()[:2]
            if policy is None:
                action = np.zeros(12)
            else:
                x = obs if skill_pad is None else np.concatenate([obs, skill_pad.astype(obs.dtype)])
                with torch.inference_mode():
                    action = policy.act_inference(torch.from_numpy(x).unsqueeze(0))[0].numpy()
            obs, reward, done, info = env.step(action)
            if not np.isfinite(obs).all() or not math.isfinite(reward):
                raise RuntimeError(f"nonfinite: {job['checkpoint']} {job['course']} seed {seed}")
            path_len += float(np.linalg.norm(env._get_base_pos()[:2] - prev))
            xte.append(info["cross_track_error"])
            hdg.append(info["goal_heading_error"])
            sat.append(info["torque_saturation"])
            clipped += int(info["reward_clipped"])
            if done:
                terminal = ("fall" if info["fell"] else "heading" if info["yaw_fail"]
                            else "success" if info["success"] else "timeout")
                break
        records.append(dict(
            checkpoint=job["checkpoint"], label=job["label"], course=job["course"], family=job["family"],
            seed=seed, terminal=terminal or "timeout", waypoints=int(info.get("waypoints_reached", 0)),
            failed_at_goal=None if terminal == "success" else int(info.get("active_goal", 0)),
            seconds=(step + 1) * env.policy_dt, path_length=path_len,
            mean_cross_track=float(np.mean(xte)), mean_heading_error=float(np.mean(hdg)),
            mean_saturation=float(np.mean(sat)), clip_fraction=clipped / (step + 1)))
    env.close()
    return records


def summarize(records):
    out = {}
    by_label = {}
    for r in records:
        by_label.setdefault(r["label"], []).append(r)
    for label, rs in by_label.items():
        s = {"checkpoint": rs[0]["checkpoint"], "episodes": len(rs)}
        def rate(sel, outcome="success"):
            k = sum(r["terminal"] == outcome for r in sel)
            return k, len(sel)
        k, n = rate(rs)
        s["completion"] = k / n
        s["completion_wilson95"] = wilson(k, n)
        for outcome in ("fall", "heading", "timeout"):
            s[f"{outcome}_rate"] = rate(rs, outcome)[0] / n
        fams = sorted({r["family"] for r in rs})
        s["family_completion"] = {f: rate([r for r in rs if r["family"] == f])[0] /
                                  len([r for r in rs if r["family"] == f]) for f in fams}
        s["course_completion"] = {c: rate([r for r in rs if r["course"] == c])[0] /
                                  len([r for r in rs if r["course"] == c])
                                  for c in sorted({r["course"] for r in rs})}
        s["min_family_completion"] = min(s["family_completion"].values())
        succ = [r for r in rs if r["terminal"] == "success"]
        s["success_seconds_mean"] = float(np.mean([r["seconds"] for r in succ])) if succ else None
        s["success_path_length_mean"] = float(np.mean([r["path_length"] for r in succ])) if succ else None
        for key in ("mean_cross_track", "mean_heading_error", "mean_saturation", "clip_fraction"):
            s[key] = float(np.mean([r[key] for r in rs]))
        fails = [r["failed_at_goal"] for r in rs if r["failed_at_goal"] is not None]
        s["failures_by_goal"] = {str(g): fails.count(g) for g in sorted(set(fails))}
        out[label] = s
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[], help="run dirs or experiment dirs (globbed)")
    ap.add_argument("--checkpoints", nargs="*", default=[])
    ap.add_argument("--every", type=int, default=200, help="evaluate checkpoints whose iteration %% every == 0")
    ap.add_argument("--cpg_reference", default=None, help="checkpoint whose env config defines the CPG baseline")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--courses", nargs="*", default=None, help="subset of course names")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument("--seed_base", type=int, default=VAL_SEED_BASE,
                    help="30000 = selection seeds, 40000 = confirmation seeds, 50000 = final test only")
    ap.add_argument("--final_test", action="store_true", help="required to use the reserved 50000+ seeds")
    ap.add_argument("--random_divisor", type=int, default=5,
                    help="episodes per random course = episodes // random_divisor")
    ap.add_argument("--cmd_range", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="SPEC CHANGE: override the commanded speed range. Labels get a '@cmdLO-HI' "
                         "suffix and the range is recorded in summary.json; never mix with default-spec results.")
    ap.add_argument("--noise_push", action="store_true",
                    help="Robustness run: keep training observation noise and random pushes (policy actions stay "
                         "deterministic). Labels get a '@noise_push' suffix.")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cmd_range = sorted(args.cmd_range) if args.cmd_range else None
    suffix = f"@cmd{cmd_range[0]:g}-{cmd_range[1]:g}" if cmd_range else ""
    suffix += "@noise_push" if args.noise_push else ""
    if (args.seed_base >= FINAL_TEST_SEED_BASE) != args.final_test:
        raise SystemExit("Seeds >= 50000 are reserved: use them only together with --final_test")

    ckpts = list(args.checkpoints)
    for pattern in args.runs:
        for d in sorted(glob.glob(pattern)):
            for p in sorted(Path(d).rglob("ckpt_*.pt")):
                it = int(p.stem.split("_")[1])
                if it % args.every == 0 or it in (1499, 3999, 7999):
                    ckpts.append(str(p))
    ckpts = list(dict.fromkeys(ckpts))
    labels = checkpoint_labels(ckpts)
    courses = validation_courses()
    if args.courses:
        courses = {k: v for k, v in courses.items() if k in args.courses}
    jobs = []
    for ck in ckpts:
        for name, (family, pts) in courses.items():
            n = args.episodes if family != "random" else max(1, args.episodes // args.random_divisor)
            jobs.append(dict(checkpoint=ck, label=labels[ck] + suffix, course=name, family=family,
                             points=pts, episodes=n, cpg=False, seed_base=args.seed_base,
                             cmd_range=cmd_range, noise_push=args.noise_push))
    if args.cpg_reference:
        for name, (family, pts) in courses.items():
            n = args.episodes if family != "random" else max(1, args.episodes // args.random_divisor)
            jobs.append(dict(checkpoint=args.cpg_reference, label="zero_residual_cpg" + suffix, course=name,
                             family=family, points=pts, episodes=n, cpg=True, seed_base=args.seed_base,
                             cmd_range=cmd_range, noise_push=args.noise_push))
    os.makedirs(args.out, exist_ok=True)
    print(f"{len(ckpts)} checkpoints x {len(courses)} courses -> {len(jobs)} jobs on {args.workers} workers")
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for res in pool.map(evaluate_job, jobs):
            records.extend(res)
    summary = summarize(records)
    with open(os.path.join(args.out, "episodes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader(); w.writerows(records)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump({"val_seed_base": args.seed_base, "cmd_range_override": cmd_range, "noise_push": args.noise_push, "reserved_final_test_seed_base": FINAL_TEST_SEED_BASE,
                   "courses": {k: {"family": v[0], "points": v[1]} for k, v in courses.items()},
                   "summary": summary}, f, indent=2)
    print(f"{'label':55s} {'compl':>6s} {'minfam':>6s} {'orig':>5s} {'wide':>5s} {'rand':>5s} "
          f"{'fall':>5s} {'head':>5s} {'tout':>5s} {'t_succ':>6s}")
    for label, s in sorted(summary.items()):
        fc = s["family_completion"]
        print(f"{label:55s} {s['completion']:6.2f} {s['min_family_completion']:6.2f} "
              f"{fc.get('original', float('nan')):5.2f} {fc.get('wide', float('nan')):5.2f} "
              f"{fc.get('random', float('nan')):5.2f} {s['fall_rate']:5.2f} {s['heading_rate']:5.2f} "
              f"{s['timeout_rate']:5.2f} {s['success_seconds_mean'] or float('nan'):6.2f}")


if __name__ == "__main__":
    main()
