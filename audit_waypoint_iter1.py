"""Independent, episode-seeded confirmation and generalization checks. No training."""
import copy
import csv
import dataclasses
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
import torch

from a1_parkour_mujoco.config import A1EnvConfig
from a1_parkour_mujoco.env import A1FlatEnv
from a1_parkour_mujoco.policy import ActorCritic

CHECKPOINTS = {
    '3200': 'logs/a1_waypoint_v1/20261025_212847/ckpt_003200.pt',
    '3800': 'logs/a1_waypoint_v1/20261026_085423/ckpt_003800.pt',
    '6200': 'logs/a1_waypoint_v1/20261026_085423/ckpt_006200.pt',
    '7999': 'logs/a1_waypoint_v1/20261026_085423/ckpt_007999.pt',
}


def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    center = (p + z*z/(2*n)) / (1 + z*z/n)
    radius = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return [center-radius, center+radius]


def restore(checkpoint):
    cfg = A1EnvConfig()
    for name, value in checkpoint['env_config'].items():
        if isinstance(value, dict):
            for key, setting in value.items():
                setattr(getattr(cfg, name), key, setting)
        else:
            setattr(cfg, name, value)
    cfg.obs.add_noise = False
    cfg.domain_rand.push_robots = False
    return cfg


def configure(cfg, scenario):
    points = np.asarray(cfg.waypoint.points)
    if scenario == 'mirror':
        cfg.waypoint.points = tuple(map(tuple, points * [1., -1.]))
    elif scenario == 'wide_zigzag':
        cfg.waypoint.points = ((2., 0.), (4., 1.2), (6., 0.))
    elif scenario in ('left30', 'right30'):
        angle = math.radians(30 if scenario == 'left30' else -30)
        rot = np.array([[math.cos(angle), -math.sin(angle)],
                        [math.sin(angle), math.cos(angle)]])
        cfg.waypoint.points = tuple(map(tuple, points @ rot.T))
    elif scenario == 'frame60':
        angle = math.radians(60)
        rot = np.array([[math.cos(angle), -math.sin(angle)],
                        [math.sin(angle), math.cos(angle)]])
        offset = np.array([2., -3.])
        cfg.waypoint.points = tuple(map(tuple, points @ rot.T + offset))
        cfg.init_state.pos = (2., -3., cfg.init_state.pos[2])
        cfg.init_state.quat_wxyz = (math.cos(angle/2), 0., 0., math.sin(angle/2))
    elif scenario == 'noisy_pushes':
        cfg.obs.add_noise = True
        cfg.domain_rand.push_robots = True
    return cfg


def evaluate_case(label, scenario, n, output, cpg=False):
    path = Path(CHECKPOINTS[label])
    ckpt = torch.load(path, map_location='cpu')
    cfg = configure(restore(ckpt), scenario)
    env = A1FlatEnv(copy.deepcopy(cfg))
    policy = ActorCritic(env.observation_space_dim, env.action_space_dim, **ckpt['policy_config'])
    policy.load_state_dict(ckpt['actor_critic'])
    policy.eval()
    episodes = []
    try:
        for j in range(n):
            seed = 10000+j
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            obs = env.reset()
            error, speeds, yaw_errors = [], [], []
            path_length, ret, discounted = 0., 0., 0.
            terms = {}
            terminal = None
            for step in range(env.max_steps):
                previous = env._get_base_pos()[:2]
                if env._goal_distance() > cfg.waypoint.acceptance_radius:
                    yaw_errors.append(abs(env._heading_error()))
                if cpg:
                    action = np.zeros(12)
                else:
                    with torch.inference_mode():
                        action = policy.act_inference(torch.from_numpy(obs).unsqueeze(0))[0].numpy()
                obs, reward, done, info = env.step(action)
                if not np.isfinite(obs).all() or not math.isfinite(reward):
                    raise RuntimeError(f'Nonfinite state/reward: {label} {scenario} seed {seed}')
                path_length += float(np.linalg.norm(env._get_base_pos()[:2] - previous))
                ret += reward
                discounted += 0.99**step * reward
                error.append(info['tracking_error'])
                speeds.append(info['fwd_vel'])
                for key, value in info['reward_breakdown'].items():
                    terms[key] = terms.get(key, 0.) + float(value)
                if done:
                    terminal = ('fall' if info['fell'] else 'heading' if info['yaw_fail']
                                else 'success' if info['success'] else 'timeout')
                    break
            episodes.append(dict(seed=seed, terminal=terminal, steps=step+1,
                waypoints=info['waypoints_reached'], seconds=(step+1)*env.policy_dt,
                return_total=ret, return_discounted=discounted,
                mean_speed=float(np.mean(speeds)), tracking_mae=float(np.mean(error)),
                path_length=path_length, final_distance=env._goal_distance(),
                max_heading_error_deg=math.degrees(max(yaw_errors, default=0.)), reward_terms=terms))
        k = sum(e['terminal'] == 'success' for e in episodes)
        success_times = [e['seconds'] for e in episodes if e['terminal'] == 'success']
        summary = dict(checkpoint=label, scenario=scenario, cpg=cpg, n=n, successes=k,
            completion=k/n, wilson95=wilson(k, n),
            failures={t: sum(e['terminal'] == t for e in episodes) for t in ('fall', 'heading', 'timeout')},
            mean_waypoints=float(np.mean([e['waypoints'] for e in episodes])),
            success_time_mean=float(np.mean(success_times)) if success_times else None,
            mean_speed=float(np.mean([e['mean_speed'] for e in episodes])),
            tracking_mae=float(np.mean([e['tracking_mae'] for e in episodes])),
            mean_return=float(np.mean([e['return_total'] for e in episodes])),
            mean_discounted_return=float(np.mean([e['return_discounted'] for e in episodes])))
        name = f"{label}_{scenario}{'_cpg' if cpg else ''}"
        (output / f'{name}.json').write_text(json.dumps(dict(summary=summary, episodes=episodes,
            env_config=dataclasses.asdict(cfg), checkpoint_path=str(path),
            checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest()), indent=2), encoding='utf-8')
        print(json.dumps(summary), flush=True)
        return summary
    finally:
        env.close()


def historical_audit(output):
    path = Path('logs/waypoint_checkpoint_review/20261026_105358/summary.json')
    old = json.loads(path.read_text())
    print('Historical summary keys:', list(old), flush=True)
    runs = []
    for directory in sorted(Path('logs/a1_waypoint_v1').iterdir()):
        csv_path = directory / 'training_log.csv'
        if not csv_path.exists():
            continue
        with csv_path.open() as f:
            rows = list(csv.DictReader(f))
        runs.append(dict(run=directory.name, rows=len(rows), first=rows[0]['iteration'],
                         last=rows[-1]['iteration'], final_return=rows[-1]['ep_rew_mean'],
                         final_length=rows[-1]['ep_len_mean']))
    (output / 'history.json').write_text(json.dumps(dict(runs=runs,
        counted_policy_transitions=sum(r['rows'] for r in runs)*16*24,
        saved_checkpoints=len(list(Path('logs/a1_waypoint_v1').glob('*/ckpt_*.pt'))),
        historical_summary=old), indent=2), encoding='utf-8')
    print('Training stages:', json.dumps(runs), flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--include-wide-turns', action='store_true',
                        help='Also replay the three supplemental wider-turn comparisons (320 total episodes)')
    args = parser.parse_args()
    torch.set_num_threads(1)
    output = Path('logs/waypoint_research_audit') / datetime.now().strftime('%Y%m%d_%H%M%S')
    output.mkdir(parents=True)
    print('Output:', output, flush=True)
    historical_audit(output)
    plan = [('3200', 'nominal', 50, False), ('3800', 'nominal', 30, False),
            ('6200', 'nominal', 30, False), ('7999', 'nominal', 20, False),
            ('3200', 'nominal', 50, True), ('3200', 'mirror', 15, False),
            ('3200', 'left30', 15, False), ('3200', 'right30', 15, False),
            ('3200', 'frame60', 15, False), ('3200', 'noisy_pushes', 20, False)]
    if args.include_wide_turns:
        plan.extend((label, 'wide_zigzag', 20, False) for label in ('3200', '3800', '6200'))
    # Write the fixed plan before observing any new results.
    (output / 'plan.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
    results = []
    for label, scenario, n, cpg in plan:
        results.append(evaluate_case(label, scenario, n, output, cpg))
        (output / 'summary.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    print('DONE', output, flush=True)
