"""Comparison tables for the phase 5+ segments.

    python phase_5_plus/scripts/summarize.py --terrain logs/terrain_validation/B_confirm \
        [--route logs/waypoint_v2_validation/B_flat_check] [--select]

Columns (as in handoff §24): flat, hurdle, step, gap = success rate per type over the evaluated
levels; obstacle = mean of hurdle, step and gap; L6-9 = mean success over hurdle and step levels
6-9; route = flat route suite completion; then jump metrics at hurdle L6 (approach speed, peak base
height over the top, flight rate).

--select: per run (experiment directory), mean obstacle success over all checkpoints after update 0,
then the top checkpoints by obstacle success, for checkpoint selection on seeds 30000+.
"""
import argparse
import json
import os
import re
from collections import defaultdict


def load(path):
    with open(os.path.join(path, "summary.json")) as f:
        return json.load(f)["summary"]


def row_for(entry):
    bt = entry["by_type"]
    get = lambda t: bt[t]["success_rate"] if t in bt else None
    obst = [get(t) for t in ("hurdle", "step", "gap") if get(t) is not None]
    hi = []
    for t in ("hurdle", "step"):
        for lv, cell in bt.get(t, {}).get("levels", {}).items():
            if int(lv) >= 6:
                hi.append(cell["success_rate"])
    h6 = bt.get("hurdle", {}).get("levels", {}).get("6", {}).get("jump", {})
    return {
        "flat": get("flat"), "hurdle": get("hurdle"), "step": get("step"), "gap": get("gap"),
        "obstacle": sum(obst) / len(obst) if obst else None,
        "L6-9": sum(hi) / len(hi) if hi else None,
        "v_app_h6": h6.get("approach_speed"), "peak_h6": h6.get("peak_over_top"),
        "flight_h6": h6.get("flight_rate"),
    }


def short(label):
    return label.split("@")[0]


def fmt(v, nd=2):
    return "–" if v is None else f"{v:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--terrain", required=True)
    ap.add_argument("--route")
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--top", type=int, default=12)
    a = ap.parse_args()

    terr = load(a.terrain)
    route = {}
    if a.route:
        for lab, e in load(a.route).items():
            route[e["checkpoint"]] = e["completion"]

    rows = []
    for lab, e in terr.items():
        r = row_for(e)
        r["label"] = lab
        r["ckpt"] = e["checkpoint"]
        r["route"] = route.get(e["checkpoint"])
        rows.append(r)

    if a.select:
        by_run = defaultdict(list)
        for r in rows:
            m = re.search(r"ckpt_(\d+)", r["ckpt"])
            if m and int(m.group(1)) > 0:
                by_run[os.path.dirname(r["ckpt"])].append(r)
        print("| run | ckpts | mean obstacle | mean L6-9 | best ckpt (obstacle) |")
        print("|---|---|---|---|---|")
        for run, rs in sorted(by_run.items()):
            mo = sum(x["obstacle"] for x in rs) / len(rs)
            ml = sum(x["L6-9"] or 0 for x in rs) / len(rs)
            best = max(rs, key=lambda x: x["obstacle"])
            print(f"| {run} | {len(rs)} | {mo:.3f} | {ml:.3f} | {short(best['label'])} ({best['obstacle']:.3f}) |")
        print()
        rows.sort(key=lambda x: -(x["obstacle"] or 0))
        rows = rows[: a.top]

    print("| policy | flat | hurdle | step | gap | obstacle | L6-9 | route | v_app H6 | peak H6 | flight H6 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {short(r['label'])} | {fmt(r['flat'])} | {fmt(r['hurdle'])} | {fmt(r['step'])} | "
              f"{fmt(r['gap'])} | {fmt(r['obstacle'], 3)} | {fmt(r['L6-9'])} | {fmt(r['route'])} | "
              f"{fmt(r['v_app_h6'])} | {fmt(r['peak_h6'])} | {fmt(r['flight_h6'])} |")


if __name__ == "__main__":
    main()
