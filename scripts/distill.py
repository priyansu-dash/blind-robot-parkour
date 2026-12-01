#!/usr/bin/env python3
"""Distil a skill switch (.switch.json: default + gap policy) into one network with DAgger.

The student has the teachers' architecture and observation layout and starts from the default
teacher's weights, so it only has to learn the gap teacher's behaviour inside wide-gap zones
while keeping the default behaviour elsewhere.

Loop (one update):
  1. Roll out T steps in N environments. The executed action is the teacher's with probability
     beta (per environment and step), otherwise the student's; beta falls linearly from
     --beta START to 0 over --beta_iters updates (DAgger: the student learns on its own states).
  2. Label every visited observation with the switch's action and append it to a FIFO buffer.
  3. Several epochs of minibatch regression (MSE on the action mean) on the buffer. Samples where
     the gap teacher acts get weight --gap_weight.

Environments use the default teacher's training configuration (terrain curriculum, level-tied
commands, sprint episodes, observation noise, domain randomization), with the runtime values the
teacher saw at its last update (speed cap, take-off prior weight 0). Checkpoints have the usual
format, so eval_terrain.py, eval_waypoint_iter2.py and the viewer read them unchanged.

    python scripts/distill.py --switch logs/a1_SW_best_wide20/spec/best_wide20.switch.json \
        --experiment a1_DS_switch_s42 --seed 42 --iters 600 --num_envs 256 --num_workers 24
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import argparse
import copy
import csv
import os
import random
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--switch", required=True, help=".switch.json with default and gap teachers")
    p.add_argument("--init", default=None, help="student initial weights (default: the default teacher)")
    p.add_argument("--experiment", default="a1_distill")
    p.add_argument("--log_dir", default="logs")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--iters", type=int, default=600)
    p.add_argument("--num_envs", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=24)
    p.add_argument("--torch_threads", type=int, default=4)
    p.add_argument("--steps", type=int, default=24, help="rollout steps per update")
    p.add_argument("--beta", type=float, nargs=2, default=(1.0, 200), metavar=("START", "ITERS"),
                   help="teacher-action probability, linear START -> 0 over ITERS updates")
    p.add_argument("--buffer", type=int, default=400_000, help="FIFO buffer size in samples")
    p.add_argument("--epochs", type=int, default=2, help="passes over the newest-buffer-sized data per update")
    p.add_argument("--batch", type=int, default=8192)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gap_weight", type=float, default=3.0, help="loss weight where the gap teacher acts")
    p.add_argument("--weight_all_gaps", action="store_true",
                   help="apply --gap_weight to every jump-zone state, not only where the gap teacher acts")
    p.add_argument("--uniform_levels", action="store_true",
                   help="draw every episode's terrain level uniformly from 0-9 instead of the curriculum")
    p.add_argument("--terrain_weights", type=float, nargs=4, default=None, metavar=("FLAT", "HURDLE", "STEP", "GAP"))
    p.add_argument("--save_interval", type=int, default=50)
    return p.parse_args()


def beta_at(it, start, iters):
    return 0.0 if iters <= 0 else max(0.0, start * (1.0 - it / iters))


def main():
    args = get_args()
    from a1_parkour_mujoco.config import A1EnvConfig, apply_config_dict
    from a1_parkour_mujoco.policy import ActorCritic
    from a1_parkour_mujoco.switch_policy import build_policy, read_spec, JUMP_INDEX, SIZE_INDEX
    from a1_parkour_mujoco.vec_env import VecA1FlatEnv

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)

    spec = read_spec(args.switch)
    base = torch.load(spec["default"], map_location="cpu", weights_only=True)
    cfg = apply_config_dict(A1EnvConfig(), base["env_config"])
    if args.terrain_weights is not None:
        cfg.terrain.weights = tuple(args.terrain_weights)
    if args.uniform_levels:
        cfg.terrain.uniform_levels = True
    env = VecA1FlatEnv(num_envs=args.num_envs, cfg=cfg, num_workers=args.num_workers, seed=args.seed)
    runtime = {}
    if base.get("speed_cap"):
        runtime["speed_cap"] = float(base["speed_cap"])
    if getattr(cfg.terrain, "takeoff_prior", False):
        runtime["prior_weight"] = float(base.get("prior_weight") or 0.0)
    if base.get("cpg_fade_w") is not None:
        runtime["cpg_fade_w"] = float(base["cpg_fade_w"])
    if runtime:
        env.set_runtime(**runtime)
    obs_dim, act_dim = env.obs_dim, env.action_dim

    teacher = build_policy(args.switch, obs_dim, act_dim)
    min_size = float(spec.get("gap_min_size", 0.0)) / 0.4
    student = ActorCritic(obs_dim, act_dim, **base["policy_config"])
    init = torch.load(args.init, map_location="cpu", weights_only=True) if args.init else base
    student.load_state_dict(init["actor_critic"])
    opt = torch.optim.Adam(student.actor.parameters(), lr=args.lr)

    run_dir = os.path.join(args.log_dir, args.experiment, datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "distill_args.txt"), "w") as f:
        f.write(repr(vars(args)) + "\n" + repr(spec) + "\n")
    log = open(os.path.join(run_dir, "distill.csv"), "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["iter", "beta", "loss", "loss_gap", "loss_default", "gap_frac", "done_rate",
                     "success_rate", "fall_rate", "buffer", "seconds"])

    buf_obs = torch.zeros(args.buffer, obs_dim)
    buf_act = torch.zeros(args.buffer, act_dim)
    buf_gap = torch.zeros(args.buffer, dtype=torch.bool)
    n_buf, head = 0, 0

    def save(it):
        ckpt = copy.copy(base)
        ckpt["actor_critic"] = student.state_dict()
        ckpt["iteration"] = it
        ckpt["distilled_from"] = os.path.abspath(args.switch)
        ckpt.pop("optimizer", None)
        torch.save(ckpt, os.path.join(run_dir, f"ckpt_{it:06d}.pt"))

    obs = torch.from_numpy(env.reset()).float()
    for it in range(1, args.iters + 1):
        t0 = time.time()
        beta = beta_at(it - 1, *args.beta)
        dones = succ = falls = 0
        new_obs, new_act, new_gap = [], [], []
        student.eval()
        for _ in range(args.steps):
            with torch.no_grad():
                a_t = teacher.act_inference(obs)
                a_s = student.act_inference(obs)
            use_t = torch.rand(obs.shape[0]) < beta
            action = torch.where(use_t[:, None], a_t, a_s)
            gap = obs[:, JUMP_INDEX] > 0.5
            if min_size > 0 and not args.weight_all_gaps:
                gap &= obs[:, SIZE_INDEX] >= min_size - 1e-6
            new_obs.append(obs); new_act.append(a_t); new_gap.append(gap)
            o, _, d, infos = env.step(action.numpy())
            obs = torch.from_numpy(o).float()
            dones += int(d.sum())
            for k in np.flatnonzero(d):
                succ += bool(infos[k].get("success", False))
                falls += bool(infos[k].get("fell", False))
        for o_, a_, g_ in zip(new_obs, new_act, new_gap):
            n = o_.shape[0]
            idx = (torch.arange(n) + head) % args.buffer
            buf_obs[idx], buf_act[idx], buf_gap[idx] = o_, a_, g_
            head = (head + n) % args.buffer
            n_buf = min(args.buffer, n_buf + n)

        student.train()
        n_new = args.steps * args.num_envs
        n_batches = max(1, args.epochs * n_new // args.batch)
        tot = tot_g = tot_d = 0.0
        ng = nd = 0
        for _ in range(n_batches):
            idx = torch.randint(0, n_buf, (args.batch,))
            o_b, a_b, g_b = buf_obs[idx], buf_act[idx], buf_gap[idx]
            pred = torch.tanh(student.actor(o_b)) * 2.0
            per = F.mse_loss(pred, a_b, reduction="none").mean(dim=1)
            w = torch.where(g_b, torch.full_like(per, args.gap_weight), torch.ones_like(per))
            loss = (w * per).sum() / w.sum()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(student.actor.parameters(), 1.0)
            opt.step()
            tot += loss.item()
            if g_b.any():
                tot_g += per[g_b].mean().item(); ng += 1
            if (~g_b).any():
                tot_d += per[~g_b].mean().item(); nd += 1
        gap_frac = float(torch.cat(new_gap).float().mean())
        row = [it, round(beta, 3), tot / n_batches, tot_g / max(1, ng), tot_d / max(1, nd), gap_frac,
               dones, succ / max(1, dones), falls / max(1, dones), n_buf, round(time.time() - t0, 2)]
        writer.writerow(row); log.flush()
        if it % 10 == 0 or it == 1:
            print(f"it {it:4d} beta {beta:.2f} loss {row[2]:.4f} (gap {row[3]:.4f}, default {row[4]:.4f}) "
                  f"gap_frac {gap_frac:.3f} eps {dones} succ {row[7]:.2f} fall {row[8]:.2f} {row[10]:.1f}s", flush=True)
        if it % args.save_interval == 0 or it == args.iters:
            save(it)
    log.close()
    env.close()
    print("run dir:", run_dir)


if __name__ == "__main__":
    main()
