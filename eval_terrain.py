#!/usr/bin/env python3
"""Phase 5 evaluation: obstacle crossing at fixed terrain levels.

For every checkpoint, obstacle type and level, runs N deterministic episodes (no observation noise
or pushes; domain randomization as in the checkpoint's config) on the straight obstacle course
(approach 1.8 m, landing 3.2 m, goal 5.5 m; obstacle at 2.5 m). The terrain curriculum is off and
the level is fixed. "flat" uses the same course without an obstacle, as a control.

Metrics per (type, level):
  cross    base got past the landing point (obstacle_x + promote_margin = 3.2 m): the obstacle metric
  success  all three goals reached within the episode
  fall / heading / timeout   how the other episodes ended

Plan Gate 4 asks for crossing "more often than an untrained baseline": compare against the
zero-residual CPG gait (--cpg_reference) and against the flat-ground parent policies.

Seeds: episode j of every (type, level) uses seed seed_base + j, so types, levels and checkpoints
are compared on the same robots and commands. 30000+ = selection, 40000+ = confirmation; 50000+ is
reserved and requires --final_test.

Speed commands default to 0.5-0.8 m/s, the specification the Phase 3 gate passed under; labels carry
the range.

    python eval_terrain.py --checkpoints <ckpt.pt> [...] --out logs/terrain_validation/<name>
    python eval_terrain.py --runs "logs/a1_terrain_*" --every 100 --out ...
"""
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

from eval_waypoint_iter2 import FINAL_TEST_SEED_BASE, _load, checkpoint_labels, wilson

TYPES = ("flat", "hurdle", "step", "gap")


def evaluate_job(job):
    """One (checkpoint, type, level) -> list of episode records."""
    import torch
    torch.set_num_threads(1)
    from a1_parkour_mujoco.env import A1FlatEnv
    from a1_parkour_mujoco.policy import ActorCritic
    from a1_parkour_mujoco.terrain import obstacle_size
    ckpt, cfg = _load(job["checkpoint"], job["cmd_range"])
    t = cfg.terrain
    t.enabled = True
    t.fixed_type = job["type"]
    t.fixed_level = job["level"]
    t.curriculum = False
    if job.get("swing_per_leg"):
        t.swing_boost = True
        t.swing_per_leg = True
    if job.get("front_brace") is not None:
        t.front_brace = float(job["front_brace"])
    t.stall_terminate = False   # training-only: score every policy to the full time limit
    cfg.waypoint.points = tuple(map(tuple, t.goals))      # flat control: same straight course
    env = A1FlatEnv(copy.deepcopy(cfg))
    policy = None
    if not job["cpg"]:
        policy = ActorCritic(env.observation_space_dim, env.action_space_dim, **ckpt["policy_config"])
        policy.load_state_dict(ckpt["actor_critic"])
        policy.eval()
    landing_x = t.obstacle_x + t.promote_margin
    records = []
    for j in range(job["episodes"]):
        seed = job["seed_base"] + j
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        obs = env.reset()
        terminal, info, step = None, {}, 0
        for step in range(env.max_steps):
            if policy is None:
                action = np.zeros(12)
            else:
                with torch.inference_mode():
                    action = policy.act_inference(torch.from_numpy(obs).unsqueeze(0))[0].numpy()
            obs, reward, done, info = env.step(action)
            if not np.isfinite(obs).all() or not math.isfinite(reward):
                raise RuntimeError(f"nonfinite: {job['checkpoint']} {job['type']}@{job['level']} seed {seed}")
            if done:
                terminal = ("fall" if info["fell"] else "heading" if info["yaw_fail"]
                            else "success" if info["success"] else "timeout")
                break
        max_x = float(env._terrain.max_x)
        records.append(dict(
            checkpoint=job["checkpoint"], label=job["label"], type=job["type"], level=job["level"],
            size_m=round(obstacle_size(t, job["type"], job["level"]), 4), seed=seed,
            terminal=terminal or "timeout", crossed=bool(max_x >= landing_x),
            waypoints=int(info.get("waypoints_reached", 0)), max_x=round(max_x, 3),
            seconds=round((step + 1) * env.policy_dt, 2)))
    env.close()
    return records


def summarize(records):
    out = {}
    for label in sorted({r["label"] for r in records}):
        rs = [r for r in records if r["label"] == label]
        s = {"checkpoint": rs[0]["checkpoint"], "episodes": len(rs), "by_type": {}}
        for kind in TYPES:
            kr = [r for r in rs if r["type"] == kind]
            if not kr:
                continue
            levels = {}
            for lvl in sorted({r["level"] for r in kr}):
                lr = [r for r in kr if r["level"] == lvl]
                n = len(lr)
                k_cross = sum(r["crossed"] for r in lr)
                k_succ = sum(r["terminal"] == "success" for r in lr)
                levels[str(lvl)] = {
                    "size_m": lr[0]["size_m"], "episodes": n,
                    "cross_rate": k_cross / n, "cross_wilson95": wilson(k_cross, n),
                    "success_rate": k_succ / n,
                    **{f"{o}_rate": sum(r["terminal"] == o for r in lr) / n for o in ("fall", "heading", "timeout")},
                }
            k = sum(r["crossed"] for r in kr)
            s["by_type"][kind] = {"cross_rate": k / len(kr), "cross_wilson95": wilson(k, len(kr)),
                                  "success_rate": sum(r["terminal"] == "success" for r in kr) / len(kr),
                                  "levels": levels}
        out[label] = s
    return out


def print_table(summary):
    for label, s in summary.items():
        print(f"\n{label}")
        levels = sorted({int(l) for t in s["by_type"].values() for l in t["levels"]})
        print(f"  {'type':7s} " + " ".join(f"{'L' + str(l):>13s}" for l in levels) + "   (cross / success)")
        for kind, t in s["by_type"].items():
            cells = []
            for l in levels:
                c = t["levels"].get(str(l))
                cells.append(f"{c['cross_rate']:5.2f} / {c['success_rate']:4.2f}" if c else f"{'-':>13s}")
            print(f"  {kind:7s} " + " ".join(f"{c:>13s}" for c in cells))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=[], help="run or experiment dirs (globbed)")
    ap.add_argument("--checkpoints", nargs="*", default=[])
    ap.add_argument("--every", type=int, default=100, help="from --runs, evaluate checkpoints whose iteration %% every == 0")
    ap.add_argument("--cpg_reference", default=None, help="checkpoint whose env config defines the zero-residual CPG baseline")
    ap.add_argument("--types", nargs="+", default=list(TYPES), choices=TYPES)
    ap.add_argument("--levels", nargs="+", type=int, default=[0, 3, 6, 9])
    ap.add_argument("--episodes", type=int, default=20, help="episodes per (type, level)")
    ap.add_argument("--seed_base", type=int, default=30000,
                    help="30000 = selection, 40000 = confirmation, 50000+ reserved (needs --final_test)")
    ap.add_argument("--final_test", action="store_true")
    ap.add_argument("--cmd_range", type=float, nargs=2, default=[0.5, 0.8], metavar=("LO", "HI"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument("--swing_per_leg", action="store_true",
                    help="override: evaluate with the per-leg lift-then-reach swing (implies swing_boost)")
    ap.add_argument("--front_brace", type=float, default=None,
                    help="override terrain.front_brace [rad] (with --swing_per_leg)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if (args.seed_base >= FINAL_TEST_SEED_BASE) != args.final_test:
        raise SystemExit("Seeds >= 50000 are reserved: use them only together with --final_test")
    cmd_range = sorted(args.cmd_range)
    suffix = f"@cmd{cmd_range[0]:g}-{cmd_range[1]:g}" + ("+perleg" if args.swing_per_leg else "") + (
        f"+brace{args.front_brace:g}" if args.front_brace is not None else "")

    ckpts = list(args.checkpoints)
    for pattern in args.runs:
        for d in sorted(glob.glob(pattern)):
            for p in sorted(Path(d).rglob("ckpt_*.pt")):
                if int(p.stem.split("_")[1]) % args.every == 0:
                    ckpts.append(str(p))
    ckpts = list(dict.fromkeys(ckpts))
    if not ckpts and not args.cpg_reference:
        raise SystemExit("no checkpoints given")
    labels = checkpoint_labels(ckpts)
    jobs = []
    for ck, cpg, label in [(c, False, labels[c]) for c in ckpts] + (
            [(args.cpg_reference, True, "zero_residual_cpg")] if args.cpg_reference else []):
        for kind in args.types:
            for lvl in (args.levels if kind != "flat" else [0]):
                jobs.append(dict(checkpoint=ck, label=label + suffix, type=kind, level=lvl, cpg=cpg, swing_per_leg=args.swing_per_leg, front_brace=args.front_brace,
                                 episodes=args.episodes, seed_base=args.seed_base, cmd_range=cmd_range))
    os.makedirs(args.out, exist_ok=True)
    print(f"{len(ckpts) + bool(args.cpg_reference)} policies x {len(jobs) // max(1, len(ckpts) + bool(args.cpg_reference))} "
          f"(type, level) -> {len(jobs)} jobs, {args.episodes} episodes each, on {args.workers} workers")
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for res in pool.map(evaluate_job, jobs):
            records.extend(res)
    summary = summarize(records)
    with open(os.path.join(args.out, "episodes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader(); w.writerows(records)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump({"seed_base": args.seed_base, "cmd_range": cmd_range, "types": args.types,
                   "levels": args.levels, "episodes_per_cell": args.episodes, "summary": summary}, f, indent=2)
    print_table(summary)
    print(f"\nresult dir: {args.out}  seed base: {args.seed_base}  cmd range: {cmd_range}")


if __name__ == "__main__":
    main()
