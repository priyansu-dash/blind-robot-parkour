"""Bit-identical replay check: re-run a subset of a stored eval_terrain result and compare episodes.

    python phase_5_plus/scripts/replay_check.py --ref logs/terrain_validation/A_confirm \
        --checkpoint <ckpt> --types hurdle step gap --levels 3 6 --episodes 10
Exit code 0 when every compared episode matches (terminal, crossed, max_x, seconds), 1 otherwise.
"""
import argparse
import csv
import os
import subprocess
import sys
import tempfile

PY = sys.executable
ap = argparse.ArgumentParser()
ap.add_argument("--ref", required=True)
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--types", nargs="+", default=["hurdle", "step", "gap"])
ap.add_argument("--levels", nargs="+", default=["3", "6"])
ap.add_argument("--episodes", type=int, default=10)
a = ap.parse_args()
with tempfile.TemporaryDirectory() as tmp:
    subprocess.run([PY, "scripts/eval_terrain.py", "--checkpoints", a.checkpoint, "--types", *a.types, "--levels", *a.levels,
                    "--episodes", str(a.episodes), "--seed_base", "40000", "--workers", "24", "--out", tmp],
                   check=True, stdout=subprocess.DEVNULL)
    new = list(csv.DictReader(open(os.path.join(tmp, "episodes.csv"))))
ref = {(r["checkpoint"], r["type"], r["level"], r["seed"]): r for r in csv.DictReader(open(os.path.join(a.ref, "episodes.csv")))}
keys = ("terminal", "crossed", "max_x", "seconds")
bad = 0
for r in new:
    k = (r["checkpoint"], r["type"], r["level"], r["seed"])
    if k not in ref:
        print("missing in reference:", k); bad += 1; continue
    if any(r[x] != ref[k][x] for x in keys):
        print("MISMATCH", k, [(x, r[x], ref[k][x]) for x in keys if r[x] != ref[k][x]]); bad += 1
print(f"replay check: {len(new)} episodes, {bad} mismatches")
sys.exit(1 if bad else 0)
