"""Go/no-go check after the first B5 run. Passes only when all three hold:
  1. command following: quick flat route suite at 0.5-0.8 m/s (16 courses x 10 episodes, seeds
     30000+), completion >= 0.90 (segment-A winner 1.00, B3 s43/700 0.575 on the same seeds);
  2. speed: the checkpoint's speed cap rose above 1.0 m/s;
  3. obstacles: hurdle and step L6 at the checkpoint's level-tied commands (20 episodes each, seeds
     30000+), mean success >= 0.70 (B3 s43/700: 0.85 / 0.88 on 40000+).

    python phase_5_plus/scripts/slow_check.py <ckpt> [out_prefix]      (exit 0 = pass)
"""
import json
import os
import subprocess
import sys

import torch

ckpt = sys.argv[1]
run = ckpt.split("/")[1]
prefix = sys.argv[2] if len(sys.argv) > 2 else f"slow_check_{run}"
route_out = f"logs/waypoint_v2_validation/{prefix}"
terr_out = f"logs/terrain_validation/{prefix}"
quiet = dict(check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
subprocess.run([sys.executable, "scripts/eval_waypoint_iter2.py", "--seed_base", "30000", "--episodes", "10",
                "--cmd_range", "0.5", "0.8", "--workers", "24", "--checkpoints", ckpt, "--out", route_out], **quiet)
subprocess.run([sys.executable, "scripts/eval_terrain.py", "--checkpoints", ckpt, "--types", "hurdle", "step", "--levels", "6",
                "--episodes", "20", "--seed_base", "30000", "--workers", "24", "--level_cmd", "--out", terr_out], **quiet)
route = list(json.load(open(os.path.join(route_out, "summary.json")))["summary"].values())[0]
terr = list(json.load(open(os.path.join(terr_out, "summary.json")))["summary"].values())[0]["by_type"]
obst = (terr["hurdle"]["levels"]["6"]["success_rate"] + terr["step"]["levels"]["6"]["success_rate"]) / 2
cap = float(torch.load(ckpt, map_location="cpu", weights_only=False).get("speed_cap") or 0.0)
checks = [("route completion", route["completion"], route["completion"] >= 0.90),
          ("speed cap [m/s]", cap, cap > 1.0),
          ("hurdle/step L6 success (level-tied)", obst, obst >= 0.70)]
for name, value, ok in checks:
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {value:.3f}")
print(f"route timeouts {route['timeout_rate']:.3f}, falls {route['fall_rate']:.3f}; "
      f"hurdle L6 {terr['hurdle']['levels']['6']['success_rate']:.2f}, step L6 {terr['step']['levels']['6']['success_rate']:.2f}")
ok = all(c[2] for c in checks)
print("SLOW_CHECK", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
