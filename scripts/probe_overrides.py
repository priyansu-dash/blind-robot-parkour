"""Open-loop probe: score one checkpoint with terrain-config overrides, without training.

    python scripts/probe_overrides.py --checkpoint <ckpt> --sets '{}' '{"cpg_fade": 0.5}' \
        --cells hurdle:3 hurdle:6 step:6 gap:3 --episodes 10 --out logs/terrain_validation/probe_x

Every set is a JSON dict of TerrainConfig fields applied on top of the checkpoint's config; "{}" is
the checkpoint as trained. Selection seeds only (below 40000).
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from eval_terrain import evaluate_job
from eval_waypoint_iter2 import wilson


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--cells", nargs="+", default=["hurdle:3", "hurdle:6", "step:6", "gap:3"])
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed_base", type=int, default=30000)
    ap.add_argument("--cmd", type=float, nargs=2, default=[0.5, 0.8])
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.seed_base >= 40000:
        raise SystemExit("probes select; keep them on seeds below 40000")
    sets = [json.loads(s) for s in args.sets]
    cells = [(c.split(":")[0], int(c.split(":")[1])) for c in args.cells]
    jobs = []
    for si, ov in enumerate(sets):
        for kind, level in cells:
            jobs.append(dict(checkpoint=args.checkpoint, label=f"s{si}", type=kind, level=level, cpg=False,
                             episodes=args.episodes, seed_base=args.seed_base, cmd_range=list(args.cmd),
                             terrain_overrides=ov or None))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(evaluate_job, jobs, chunksize=1))
    rows = []
    for si, ov in enumerate(sets):
        recs = [r for res in results for r in res if r["label"] == f"s{si}"]
        cell = {}
        for kind, level in cells:
            cr = [r for r in recs if r["type"] == kind and r["level"] == level]
            cell[f"{kind}{level}"] = round(sum(r["terminal"] == "success" for r in cr) / len(cr), 3)
        k = sum(r["terminal"] == "success" for r in recs)
        peak = [r["peak_over_top"] for r in recs if r["peak_over_top"] == r["peak_over_top"]]
        rows.append(dict(set=ov, success=round(k / len(recs), 4), wilson95=wilson(k, len(recs)), cells=cell,
                         peak=round(float(np.mean(peak)), 4) if peak else None,
                         flight_rate=round(float(np.mean([r["flight_max_s"] >= 0.04 for r in recs])), 3)))
        print(f"{rows[-1]['success']:5.2f}  " + "  ".join(f"{k} {v:.2f}" for k, v in cell.items())
              + f"  peak {rows[-1]['peak'] or 0:.3f}  fly {rows[-1]['flight_rate']:.2f}  {ov}")
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "probe.json"), "w") as f:
        json.dump({"checkpoint": args.checkpoint, "cmd": args.cmd, "episodes": args.episodes,
                   "seed_base": args.seed_base, "rows": rows}, f, indent=2)


if __name__ == "__main__":
    main()
