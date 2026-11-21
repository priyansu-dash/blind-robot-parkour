"""Pass/fail check of command following at 0.5-0.8 m/s (B5): quick flat route suite on selection
seeds (16 courses x 10 episodes, seeds 30000+). Passes at completion >= 0.90 (segment-A winner 0.98
and B3 s43/700 0.55 on the 40000+ confirmation).

    python phase_5_plus/scripts/slow_check.py <ckpt> [out_dir]      (exit 0 = pass)
"""
import json
import os
import subprocess
import sys

ckpt = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else "logs/waypoint_v2_validation/slow_check_" + ckpt.split("/")[1]
subprocess.run([sys.executable, "eval_waypoint_iter2.py", "--seed_base", "30000", "--episodes", "10",
                "--cmd_range", "0.5", "0.8", "--workers", "24", "--checkpoints", ckpt, "--out", out],
               check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
e = list(json.load(open(os.path.join(out, "summary.json")))["summary"].values())[0]
ok = e["completion"] >= 0.90
print(f"route completion {e['completion']:.3f}  timeouts {e['timeout_rate']:.3f}  falls {e['fall_rate']:.3f}")
print("SLOW_CHECK", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
