#!/usr/bin/env python3
"""Segment D: open-loop search of the take-off prior (no training).

Adds the scripted take-off motion (TerrainConfig.takeoff_prior, weight 1) to an existing policy and
scores every parameter set on obstacle cells, next to the same policy without the prior. The best
sets are the candidates for train.py --takeoff_prior. Selection seeds (30000+) only.

Grid (each value list can be overridden):
  lead        distance of the front feet to the first edge when the motion starts [m]
  duration    length of one leg's crouch + push [s]
  hind_delay  delay of the hind legs [s]
  crouch      calf flexion of the crouch [rad] (thigh flexes half as much)
  push        calf extension of the push, front and hind [rad]
  hip         thigh extension during the push [rad]

    python scripts/search_takeoff.py --checkpoint <ckpt.pt> --cmd 1.0 --out logs/terrain_validation/takeoff_search
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import argparse
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from eval_terrain import evaluate_job
from eval_waypoint_iter2 import wilson

CELLS = (("hurdle", 6), ("hurdle", 8), ("step", 6), ("step", 8), ("gap", 3), ("gap", 5))
KEYS = ("prior_lead", "prior_duration", "prior_hind_delay", "prior_crouch", "prior_push_front",
        "prior_push_hind", "prior_hip")


def grid(args):
    for lead, dur, delay, crouch, push, hip in itertools.product(
            args.lead, args.duration, args.hind_delay, args.crouch, args.push, args.hip):
        yield dict(zip(KEYS, (lead, dur, delay, crouch, push, push, hip)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--cmd", type=float, default=1.0, help="constant speed command [m/s]")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed_base", type=int, default=30000)
    ap.add_argument("--lead", type=float, nargs="+", default=[0.15, 0.3])
    ap.add_argument("--duration", type=float, nargs="+", default=[0.3])
    ap.add_argument("--hind_delay", type=float, nargs="+", default=[0.1, 0.2])
    ap.add_argument("--crouch", type=float, nargs="+", default=[0.2, 0.4])
    ap.add_argument("--push", type=float, nargs="+", default=[0.4, 0.8])
    ap.add_argument("--hip", type=float, nargs="+", default=[0.0, 0.3])
    ap.add_argument("--prior_types", nargs="+", default=["hurdle", "step", "gap"], choices=("hurdle", "step", "gap"))
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.seed_base >= 40000:
        raise SystemExit("the search selects; keep it on seeds below 40000")

    params = [None] + list(grid(args))           # None = the policy without the prior
    jobs = []
    for pi, p in enumerate(params):
        overrides = {"takeoff_prior": True, "prior_types": tuple(args.prior_types), **p} if p else None
        for kind, level in CELLS:
            jobs.append(dict(checkpoint=args.checkpoint, label=f"p{pi}", type=kind, level=level, cpg=False,
                             episodes=args.episodes, seed_base=args.seed_base, cmd_range=[args.cmd, args.cmd],
                             terrain_overrides=overrides, prior_weight=1.0 if p else None))
    print(f"{len(params) - 1} parameter sets + baseline x {len(CELLS)} cells x {args.episodes} episodes "
          f"= {len(jobs) * args.episodes} episodes on {args.workers} workers")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(evaluate_job, jobs, chunksize=1))

    rows = []
    for pi, p in enumerate(params):
        recs = [r for res in results for r in res if r["label"] == f"p{pi}"]
        cells = {}
        for kind, level in CELLS:
            cr = [r for r in recs if r["type"] == kind and r["level"] == level]
            cells[f"{kind}{level}"] = round(sum(r["terminal"] == "success" for r in cr) / len(cr), 3)
        k = sum(r["terminal"] == "success" for r in recs)
        peak = [r["peak_over_top"] for r in recs if r["peak_over_top"] == r["peak_over_top"]]
        rows.append(dict(params=p or "no prior", success=round(k / len(recs), 4),
                         success_wilson95=wilson(k, len(recs)), cells=cells,
                         worst_cell=min(cells.values()),
                         peak_over_top=round(float(np.mean(peak)), 4) if peak else None,
                         flight_rate=round(float(np.mean([r["flight_max_s"] >= 0.04 for r in recs])), 3),
                         riser_hits=round(float(np.mean([r["riser_hits"] for r in recs])), 2)))
    base = rows[0]
    ranked = sorted(rows[1:], key=lambda r: (r["success"], r["worst_cell"]), reverse=True)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "search.json"), "w") as f:
        json.dump({"checkpoint": args.checkpoint, "cmd": args.cmd, "episodes": args.episodes,
                   "seed_base": args.seed_base, "baseline": base, "ranked": ranked}, f, indent=2)
    hdr = " ".join(f"{k + str(l):>8s}" for k, l in CELLS)
    print(f"\n{'':4s} {'succ':>5s} {hdr}  {'peak':>6s} {'fly%':>5s} {'riser':>6s}  params")

    def line(tag, r):
        p = r["params"]
        desc = p if isinstance(p, str) else " ".join(f"{k[6:]}={v:g}" for k, v in p.items() if k != "prior_push_hind")
        print(f"{tag:4s} {r['success']:5.2f} " + " ".join(f"{v:8.2f}" for v in r["cells"].values())
              + f"  {r['peak_over_top'] or 0:6.3f} {100 * r['flight_rate']:5.0f} {r['riser_hits']:6.2f}  {desc}")
    line("base", base)
    for i, r in enumerate(ranked[:args.top]):
        line(f"#{i + 1}", r)
    print(f"\nresult: {args.out}/search.json")


if __name__ == "__main__":
    main()
