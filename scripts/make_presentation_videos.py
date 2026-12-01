#!/usr/bin/env python3
"""Render every presentation comparison clip (media/presentation/videos) in parallel.

Seeds are chosen from the saved evaluations (logs/terrain_validation/presentation_compare and
logs/waypoint_v2_validation/presentation_compare, seeds 40000+): for a before/after clip, the first
seed on which the newer policy succeeds and the older ones do not cross. Each title card prints the
measured rates over all seeds of that cell, so the clip is shown next to the evidence.

    python scripts/make_presentation_videos.py                 # all clips
    python scripts/make_presentation_videos.py <clip name> ... # selected clips
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import csv, json, os, subprocess, sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
OUT = f"{ROOT}/media/presentation/videos"
os.chdir(ROOT)
os.makedirs(OUT, exist_ok=True)

P3_IT1 = "a1_waypoint_v1/20261025_212847/ckpt_003200.pt"
P3_IT2 = "logs/a1_waypoint_v2_ws_random_rv1/20261107_202740/ckpt_001400.pt"
P4 = "logs/a1_waypoint_scan_flat_s42/20261109_211615/ckpt_000700.pt"
G4 = "logs/a1_terrain_swing64_cap_s42/20261111_213205/ckpt_000300.pt"
BEST = "logs/a1_hind_L4_s44/20261112_230711/ckpt_000650.pt"

# ---- terrain episodes: (label, type, level) -> {seed: (terminal, crossed)}
T = defaultdict(dict)
for r in csv.DictReader(open("logs/terrain_validation/presentation_compare/episodes.csv")):
    key = "cpg" if r["label"].startswith("zero_residual") else r["checkpoint"]
    T[(key, r["type"], int(r["level"]))][int(r["seed"])] = (r["terminal"], r["crossed"] == "True")

def rate(key, kind, lvl):
    d = T[(key, kind, lvl)]
    return sum(v[0] == "success" for v in d.values()), sum(v[1] for v in d.values()), len(d)

def pick(kind, lvl, want_best=True, others=(P4, G4)):
    seeds = sorted(T[(BEST, kind, lvl)])
    ok = lambda s: (T[(BEST, kind, lvl)][s][0] == "success") == want_best
    for s in seeds:          # best behaves as wanted, the others do not cross
        if ok(s) and all(not T[(o, kind, lvl)][s][1] for o in others):
            return s
    for s in seeds:
        if ok(s):
            return s
    return seeds[0]

NAMES = {P4: "Before: Phase 4 policy", G4: "Early Phase 5 (Gate 4, 11 Nov)", BEST: "After: current Phase 5 policy",
         "cpg": "Untrained: CPG gait only"}
SUBS = {P4: "flat-ground scan policy, no obstacle training", G4: "swing64_cap / update 300",
        BEST: "hind_L4_s44 / update 650", "cpg": "zero residual (no learned action)"}

def rate_lines(kind, lvl, keys):
    lines = ["Same seed, same speed command in every panel (deterministic policy).",
             "Measured over 20 seeds (40000-40019): success / crossing"]
    for k in keys:
        s, c, n = rate(k, kind, lvl)
        lines.append(f"   {NAMES[k]}: {s}/{n} / {c}/{n}")
    return lines

jobs = []
def terrain(kind, lvl, keys, name, seed=None, title=None, want_best=True):
    seed = seed if seed is not None else pick(kind, lvl, want_best, [k for k in keys if k != BEST])
    jobs.append(dict(name=name, args=["terrain", "--type", kind, "--level", str(lvl), "--seed", str(seed),
        "--checkpoints", *keys, "--labels", *[NAMES[k] for k in keys], "--sublabels", *[SUBS[k] for k in keys],
        "--lines", *rate_lines(kind, lvl, keys)] + (["--title", title] if title else [])))

THREE = [P4, G4, BEST]
terrain("hurdle", 3, THREE, "phase5_hurdle_L3_before_after")
terrain("hurdle", 5, THREE, "phase5_hurdle_L5_before_after")
terrain("step", 3, THREE, "phase5_step_L3_before_after")
terrain("step", 6, THREE, "phase5_step_L6_before_after")
terrain("gap", 2, THREE, "phase5_gap_L2_before_after")
terrain("gap", 4, THREE, "phase5_gap_L4_before_after")
terrain("hurdle", 3, ["cpg", BEST], "phase5_hurdle_L3_untrained_vs_trained")
terrain("hurdle", 9, [BEST], "phase5_limit_hurdle_L9", want_best=False,
        title="Limitation: hurdle level 9 (20 cm)")
terrain("gap", 6, [BEST], "phase5_limit_gap_L6", want_best=False,
        title="Limitation: gap level 6 (no jump yet)")

# ---- waypoint episodes
W = defaultdict(dict)
for r in csv.DictReader(open("logs/waypoint_v2_validation/presentation_compare/episodes.csv")):
    W[(r["checkpoint"], r["course"])][int(r["seed"])] = r["terminal"]

WN = {P3_IT1: "Before: Phase 3 iteration 1", P3_IT2: "After: Phase 3 iteration 2",
      P4: "Phase 4: + height scan (179 inputs)"}
WS = {P3_IT1: "a1_waypoint_v1 / update 3200", P3_IT2: "ws_random_rv1 / update 1400 (gate policy)",
      P4: "scan_flat_s42 / update 700"}

def wrate(k, course):
    d = W[(k, course)]
    return sum(v == "success" for v in d.values()), len(d)

def waypoint(course, keys, name, differ=True):
    seeds = sorted(W[(keys[-1], course)])
    cand = [s for s in seeds if W[(keys[-1], course)][s] == "success"
            and (W[(keys[0], course)][s] != "success") == differ]
    seed = (cand or seeds)[0]
    lines = ["Same seed, same speed command in both panels (0.5-0.8 m/s specification).",
             "Measured over 40 seeds (40000-40039): course completion"]
    lines += [f"   {WN[k]}: {wrate(k, course)[0]}/{wrate(k, course)[1]}" for k in keys]
    jobs.append(dict(name=name, args=["waypoint", "--course", course, "--seed", str(seed),
        "--checkpoints", *keys, "--labels", *[WN[k] for k in keys], "--sublabels", *[WS[k] for k in keys],
        "--lines", *lines]))

waypoint("wide_left", [P3_IT1, P3_IT2], "phase3_wide_left_iter1_vs_iter2")
waypoint("wide_right", [P3_IT1, P3_IT2], "phase3_wide_right_iter1_vs_iter2")
waypoint("original", [P3_IT1, P3_IT2], "phase3_original_iter1_vs_iter2", differ=False)
waypoint("wide_right", [P3_IT2, P4], "phase4_blind_vs_scan_wide_right", differ=False)

def run(job):
    out = f"{OUT}/{job['name']}.mp4"
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    p = subprocess.run([PY, "scripts/make_comparison_videos.py", *job["args"], "--out", out],
                       capture_output=True, text=True, env=env)
    return job["name"], p.returncode, (p.stdout + p.stderr).strip().splitlines()[-1:]

only = set(sys.argv[1:])
sel = [j for j in jobs if not only or j["name"] in only]
with ThreadPoolExecutor(8) as ex:
    for name, rc, tail in ex.map(run, sel):
        print(rc, name, tail, flush=True)
json.dump(jobs, open(f"{OUT}/clips_manifest.json", "w"), indent=1)
