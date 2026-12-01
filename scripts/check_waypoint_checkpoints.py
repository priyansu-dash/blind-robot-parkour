"""Evaluate a snapshot of saved waypoint checkpoints without touching training."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import contextlib
from datetime import datetime
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from evaluate import evaluate


def assess(path, directory, seed, episodes):
    output = directory / f"{path.parent.name}_{path.stem}_seed{seed}.json"
    args = SimpleNamespace(checkpoint=str(path), num_episodes=episodes,
                           render=False, model_path="assets/a1/a1.xml", device="cpu",
                           cmd_vel=None, cmd_vel_range=None, seed=seed, output=str(output))
    with output.with_suffix('.txt').open('w', encoding='utf-8') as stream:
        with contextlib.redirect_stdout(stream):
            result = evaluate(args)
    episode_results = result['episodes']
    row = {key: result[key] for key in ('checkpoint', 'reward_mean', 'completion_rate',
                                       'fall_rate', 'yaw_fail_rate', 'tracking_mae', 'speed_mean')}
    row.update(seed=seed, episodes=episodes,
               mean_waypoints=sum(e['waypoints_reached'] for e in episode_results) / episodes,
               mean_steps=sum(e['steps'] for e in episode_results) / episodes,
               max_waypoints=max(e['waypoints_reached'] for e in episode_results),
               record=str(output))
    print(json.dumps(row), flush=True)
    return row


if __name__ == '__main__':
    torch.set_num_threads(1)
    checkpoints = sorted(Path('logs/a1_waypoint_v1').glob('*/ckpt_*.pt'))
    directory = Path('logs/waypoint_checkpoint_review') / datetime.now().strftime('%Y%m%d_%H%M%S')
    directory.mkdir(parents=True)
    print(f"Reviewing {len(checkpoints)} saved checkpoints; results: {directory}", flush=True)
    rows = []
    failures = []
    for path in checkpoints:
        try:
            rows.append(assess(path, directory, 42, 5))
        except Exception as exc:
            failures.append({'checkpoint': str(path), 'error': repr(exc)})
            print(json.dumps(failures[-1]), flush=True)
    ranked = sorted(rows, key=lambda r: (r['completion_rate'], r['mean_waypoints'],
                                        -r['tracking_mae']), reverse=True)
    validation = [assess(Path(row['checkpoint']), directory, 123, 10) for row in ranked[:2]]
    (directory / 'summary.json').write_text(json.dumps(
        {'screening_seed42': rows, 'holdout_seed123': validation, 'errors': failures},
        indent=2), encoding='utf-8')
    print(f"Finished: {directory / 'summary.json'}", flush=True)
