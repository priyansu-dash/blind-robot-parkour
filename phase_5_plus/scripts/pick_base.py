"""Pick the base policy for segments D/E from the slow-command fine-tunes (F arms).

For every given checkpoint: flat route suite at 0.5-0.8 m/s (seeds 30000+, 16 courses x 20 episodes)
and hurdle + step L6 at level-tied commands (seeds 30000+, 20 episodes each). Among checkpoints with
obstacle success >= 0.75 the one with the highest route completion wins (ties: obstacle success).
Writes the winner's path to <out>/base.txt and a table to <out>/table.md.

    python phase_5_plus/scripts/pick_base.py --out logs/terrain_validation/F_pick <ckpt> ...
"""
import argparse
import json
import os
import subprocess
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("checkpoints", nargs="+")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
route_out, terr_out = a.out + "_route", a.out + "_terrain"
subprocess.run([sys.executable, "scripts/eval_waypoint_iter2.py", "--seed_base", "30000", "--episodes", "20", "--cmd_range",
                "0.5", "0.8", "--workers", "24", "--checkpoints", *a.checkpoints, "--out", route_out], check=True,
               stdout=subprocess.DEVNULL)
subprocess.run([sys.executable, "scripts/eval_terrain.py", "--checkpoints", *a.checkpoints, "--types", "hurdle", "step",
                "--levels", "6", "--episodes", "20", "--seed_base", "30000", "--workers", "24", "--level_cmd",
                "--out", terr_out], check=True, stdout=subprocess.DEVNULL)
route = {e["checkpoint"]: e for e in json.load(open(os.path.join(route_out, "summary.json")))["summary"].values()}
terr = {e["checkpoint"]: e for e in json.load(open(os.path.join(terr_out, "summary.json")))["summary"].values()}
rows = []
for ck in a.checkpoints:
    bt = terr[ck]["by_type"]
    obst = (bt["hurdle"]["levels"]["6"]["success_rate"] + bt["step"]["levels"]["6"]["success_rate"]) / 2
    rows.append((ck, route[ck]["completion"], route[ck]["timeout_rate"], obst))
ok = [r for r in rows if r[3] >= 0.75] or rows
best = max(ok, key=lambda r: (round(r[1], 3), r[3]))
with open(os.path.join(a.out, "table.md"), "w") as f:
    f.write("| checkpoint | route (30000+, 320 ep) | timeouts | hurdle/step L6 level-tied |\n|---|---|---|---|\n")
    for r in rows:
        f.write(f"| {r[0]}{' **(base)**' if r is best else ''} | {r[1]:.3f} | {r[2]:.3f} | {r[3]:.3f} |\n")
open(os.path.join(a.out, "base.txt"), "w").write(best[0] + "\n")
print(open(os.path.join(a.out, "table.md")).read())
print("BASE", best[0])
