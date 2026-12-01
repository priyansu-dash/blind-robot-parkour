#!/usr/bin/env python3
"""Check eval_waypoint_iter2.py results against the proposed Phase 3 navigation gate.

Gate (documentation/waypoint_iter1.md §9 D; project gates, not paper requirements):
  1. Original course: >= 95 % completion over >= 100 episodes.
  2. Route suite (every family except "original"): >= 90 % completion over >= 100 episodes.
  3. No route family below 80 % observed completion.
  4. Physical falls in the route suite: <= 2 %.
Heading failures and timeouts are reported separately. A rate that meets its threshold with fewer
episodes than required is reported as INSUFFICIENT-N, not PASS.

Not checked here (and also required): variation across TRAINING seeds, observation-noise/push
robustness, and that the evaluation ran on the reserved final-test seeds (--seed_base 50000).

Usage: python scripts/check_gate.py logs/waypoint_v2_validation/final_gate [--label SUBSTRING]
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import argparse
import csv
import json
import math
import os
import sys


REQUIRED_FAMILIES = ("gentle", "bearing", "wide", "random")


def wilson(k, n):
    if n == 0:
        return (0.0, 1.0)
    z = 1.959963984540054
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (c - r, c + r)


def verdict(ok, n, n_required):
    if not ok:
        return "FAIL"
    return "PASS" if n >= n_required else "INSUFFICIENT-N"


def check(rows):
    orig = [r for r in rows if r["family"] == "original"]
    suite = [r for r in rows if r["family"] != "original"]
    succ = lambda rs: sum(r["terminal"] == "success" for r in rs)
    count = lambda rs, t: sum(r["terminal"] == t for r in rs)
    results = []

    k, n = succ(orig), len(orig)
    rate = k / n if n else 0.0
    results.append(("original completion >= 0.95 (n >= 100)", f"{k}/{n} = {rate:.3f}",
                    wilson(k, n), verdict(rate >= 0.95, n, 100)))

    k, n = succ(suite), len(suite)
    rate = k / n if n else 0.0
    results.append(("route-suite completion >= 0.90 (n >= 100)", f"{k}/{n} = {rate:.3f}",
                    wilson(k, n), verdict(rate >= 0.90, n, 100)))

    for fam in sorted({r["family"] for r in suite}):
        fr = [r for r in suite if r["family"] == fam]
        k, n = succ(fr), len(fr)
        results.append((f"family '{fam}' completion >= 0.80", f"{k}/{n} = {k / n:.3f}",
                        wilson(k, n), "PASS" if k / n >= 0.80 else "FAIL"))
    for fam in REQUIRED_FAMILIES:
        if not any(r["family"] == fam for r in suite):
            results.append((f"family '{fam}' evaluated", "missing", (0.0, 1.0), "FAIL"))

    k, n = count(suite, "fall"), len(suite)
    rate = k / n if n else 1.0
    results.append(("route-suite falls <= 0.02 (n >= 100)", f"{k}/{n} = {rate:.3f}",
                    wilson(k, n), verdict(rate <= 0.02, n, 100)))

    info = {t: f"{count(suite, t)}/{len(suite)}" for t in ("heading", "timeout")}
    return results, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result_dir", help="directory written by eval_waypoint_iter2.py")
    ap.add_argument("--label", default=None, help="only labels containing this substring")
    args = ap.parse_args()
    with open(os.path.join(args.result_dir, "episodes.csv")) as f:
        rows = list(csv.DictReader(f))
    meta = {}
    summary_path = os.path.join(args.result_dir, "summary.json")
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            meta = json.load(f)
    seed_base = meta.get("val_seed_base")
    print(f"result dir: {args.result_dir}  seed base: {seed_base}  "
          f"cmd override: {meta.get('cmd_range_override')}")
    if seed_base is not None and seed_base < 50000:
        print("NOTE: not the reserved final-test seeds; this is development evidence, not a gate result.")
    if meta.get("noise_push"):
        print("NOTE: observation noise and pushes were on; this is the robustness report, not the main gate run.")
    labels = sorted({r["label"] for r in rows if not args.label or args.label in r["label"]})
    if not labels:
        print(f"ERROR: no results match label '{args.label}'")
        sys.exit(2)
    all_pass = True
    for label in labels:
        label_rows = [r for r in rows if r["label"] == label]
        results, info = check(label_rows)
        ok = all(v == "PASS" for *_, v in results)
        all_pass &= ok
        print(f"\n== {label}: {'GATE PASS' if ok else 'GATE NOT PASSED'}")
        for name, value, (lo, hi), v in results:
            print(f"  [{v:14s}] {name:45s} {value:18s} 95% CI [{lo:.3f}, {hi:.3f}]")
        print(f"  (reported separately) heading failures {info['heading']}, timeouts {info['timeout']}")
        suite = [r for r in label_rows if r["family"] != "original"]
        print(f"  route suite: {len(suite)} episodes over {len({r['seed'] for r in suite})} distinct reset seeds. "
              "Courses share seeds, so these intervals are optimistic.")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
