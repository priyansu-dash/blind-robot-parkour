#!/usr/bin/env python3
"""Presentation plots for Phases 3-5, drawn from the saved evaluation and training logs.

Inputs (all produced by the project's own tools):
  logs/waypoint_v2_validation/presentation_compare   eval_waypoint_iter2.py, seeds 40000+, 0.5-0.8 m/s
  logs/waypoint_v2_validation/confirm_seed40000      the same suite at 0.4-0.8 m/s
  logs/waypoint_v2_validation/warmstart_seed42       per-checkpoint validation, seeds 30000+
  logs/terrain_validation/presentation_compare       eval_terrain.py, seeds 40000+, levels 0-9
  logs/terrain_validation/hind_L4_select             per-checkpoint selection, seeds 30000+
  training_log.csv of the runs named below

    python scripts/make_presentation_plots.py [--out media/presentation/plots]
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import argparse
import csv
import json
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eval_waypoint_iter2 import wilson

# palette: categorical slots in fixed order, neutral gray for the untrained baseline
BLUE, ORANGE, AQUA, YELLOW, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a8984"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SEQ = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

P3_IT1 = "a1_waypoint_v1/20261025_212847/ckpt_003200.pt"
P3_IT2 = "logs/a1_waypoint_v2_ws_random_rv1/20261107_202740/ckpt_001400.pt"
P4 = "logs/a1_waypoint_scan_flat_s42/20261109_211615/ckpt_000700.pt"
G4 = "logs/a1_terrain_swing64_cap_s42/20261111_213205/ckpt_000300.pt"
BEST = "logs/a1_hind_L4_s44/20261112_230711/ckpt_000650.pt"
STAGES = [("cpg", "Untrained CPG gait", GRAY), (P4, "Phase 4 policy (before)", AQUA),
          (G4, "Early Phase 5 (Gate 4)", ORANGE), (BEST, "Current Phase 5 (after)", BLUE)]
SIZE_CM = {"hurdle": lambda l: 3 + l * 17 / 9, "step": lambda l: 2 + l * 2, "gap": lambda l: 5 + l * 35 / 9}


def style():
    plt.rcParams.update({
        "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titleweight": "bold",
        "axes.titlesize": 13, "axes.labelsize": 11, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "font.family": "DejaVu Sans", "font.size": 11, "lines.linewidth": 2, "figure.dpi": 150,
    })


def save(fig, out, name):
    path = os.path.join(out, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


# --------------------------------------------------------------------------- Phase 5

def terrain_cells(path="logs/terrain_validation/presentation_compare/episodes.csv"):
    cells = defaultdict(lambda: [0, 0, 0, defaultdict(int)])     # success, crossed, n, terminals
    for r in read_csv(path):
        key = "cpg" if r["label"].startswith("zero_residual") else r["checkpoint"]
        c = cells[(key, r["type"], int(r["level"]))]
        c[0] += r["terminal"] == "success"
        c[1] += r["crossed"] == "True"
        c[2] += 1
        c[3][r["terminal"]] += 1
    return cells


def plot_success_vs_level(cells, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, kind in zip(axes, ("hurdle", "step", "gap")):
        lv = np.arange(10)
        for key, name, col in STAGES:
            k = np.array([cells[(key, kind, l)][0] for l in lv])
            n = np.array([cells[(key, kind, l)][2] for l in lv])
            p = k / n
            if key == BEST:
                lo, hi = np.array([wilson(a, b) for a, b in zip(k, n)]).T
                ax.fill_between(lv, lo, hi, color=col, alpha=0.13, linewidth=0)
            ax.plot(lv, p, color=col, marker="o", markersize=5, label=name,
                    linewidth=2.6 if key == BEST else 1.8, zorder=3 if key == BEST else 2)
        ax.set_title(kind.capitalize())
        ax.set_xticks(lv)
        ax.set_xticklabels([f"L{l}\n{SIZE_CM[kind](l):.0f}" for l in lv], fontsize=9)
        ax.set_xlabel("level / obstacle size (cm)")
        ax.set_ylim(-0.03, 1.03)
    axes[0].set_ylabel("success rate (20 episodes per level)")
    axes[0].legend(loc="upper right", fontsize=9)
    fig.suptitle("Phase 5: obstacle success by level, before and after terrain training "
                 "(seeds 40000+, 0.5–0.8 m/s; band = 95 % Wilson interval of the current policy)",
                 fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, out, "phase5_success_vs_level.png")


def plot_heatmaps(cells, out, metric=0, name="phase5_success_heatmaps.png", what="success"):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    stages = STAGES[1:]
    fig, axes = plt.subplots(1, len(stages), figsize=(15, 3.2))
    for ax, (key, title, _) in zip(axes, stages):
        m = np.array([[cells[(key, t, l)][metric] / cells[(key, t, l)][2] for l in range(10)]
                      for t in ("hurdle", "step", "gap")])
        ax.imshow(m, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for i in range(3):
            for j in range(10):
                ax.text(j, i, f"{m[i, j]:.2f}".lstrip("0") if m[i, j] < 1 else "1", ha="center", va="center",
                        fontsize=9, color="white" if m[i, j] > 0.55 else INK)
        ax.set_xticks(range(10)); ax.set_xticklabels([f"L{l}" for l in range(10)], fontsize=9)
        ax.set_yticks(range(3)); ax.set_yticklabels(["hurdle", "step", "gap"])
        ax.set_title(title, fontsize=12)
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(f"Phase 5: {what} rate per obstacle type and level (20 episodes per cell, seeds 40000+)",
                 fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, out, name)


def plot_pooled(cells, out):
    kinds = ("hurdle", "step", "gap")
    fig, ax = plt.subplots(figsize=(10, 4.4))
    w = 0.2
    x = np.arange(len(kinds))
    for i, (key, name, col) in enumerate(STAGES):
        vals, errs = [], []
        for t in kinds:
            k = sum(cells[(key, t, l)][0] for l in range(10))
            n = sum(cells[(key, t, l)][2] for l in range(10))
            lo, hi = wilson(k, n)
            vals.append(k / n); errs.append((k / n - lo, hi - k / n))
        pos = x + (i - 1.5) * w
        ax.bar(pos, vals, w - 0.03, color=col, label=name, edgecolor=SURF, linewidth=2)
        ax.errorbar(pos, vals, yerr=np.clip(np.array(errs).T, 0, None), fmt="none", ecolor=INK2, elinewidth=1, capsize=3)
        for p, v in zip(pos, vals):
            ax.text(p, v + 0.06, f"{v:.2f}", ha="center", fontsize=9, color=INK2)
    ax.set_xticks(x); ax.set_xticklabels([k.capitalize() for k in kinds])
    ax.set_ylim(0, 1); ax.set_ylabel("success rate, levels 0–9 pooled (200 episodes)")
    ax.set_title("Phase 5: pooled obstacle success with 95 % Wilson intervals", loc="left")
    ax.legend(ncol=2, fontsize=9, loc="upper right")
    fig.tight_layout()
    save(fig, out, "phase5_pooled_success.png")


def plot_outcomes(cells, out):
    order = [("success", "success", BLUE), ("fall", "fall", ORANGE), ("timeout", "timeout (stuck)", YELLOW),
             ("heading", "heading limit", AQUA)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, kind in zip(axes, ("hurdle", "step", "gap")):
        bottom = np.zeros(10)
        for term, name, col in order:
            v = np.array([cells[(BEST, kind, l)][3][term] / cells[(BEST, kind, l)][2] for l in range(10)])
            ax.bar(range(10), v, 0.75, bottom=bottom, color=col, label=name, edgecolor=SURF, linewidth=1.5)
            bottom += v
        ax.set_title(f"{kind.capitalize()}: how episodes end")
        ax.set_xticks(range(10)); ax.set_xticklabels([f"L{l}" for l in range(10)])
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("fraction of episodes")
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=10, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Current Phase 5 policy: outcome by level (seeds 40000+, 20 episodes per level)",
                 fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, out, "phase5_outcomes_current.png")


def smooth(y, k=15):
    y = np.asarray(y, dtype=float)
    if len(y) < k:
        return y
    return np.convolve(np.pad(y, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")


def plot_training_levels(out):
    runs = [("logs/a1_hind_L4_s42/20261112_230711", "hind_L4 seed 42", AQUA),
            ("logs/a1_hind_L4_s43/20261112_230711", "hind_L4 seed 43", ORANGE),
            ("logs/a1_hind_L4_s44/20261112_230711", "hind_L4 seed 44 (selected)", BLUE),
            ("logs/a1_terrain_swing64_cap_s42/20261111_213205", "Gate 4 run (before sim fix)", GRAY)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, kind in zip(axes, ("hurdle", "step", "gap")):
        for d, name, col in runs:
            rows = [r for r in read_csv(os.path.join(d, "training_log.csv")) if r[f"terrain_{kind}_level"]]
            it = [int(r["iteration"]) for r in rows]
            lv = [float(r[f"terrain_{kind}_level"]) for r in rows]
            ax.plot(it, smooth(lv), color=col, label=name, linestyle="--" if col == GRAY else "-")
        ax.set_title(f"{kind.capitalize()} curriculum level")
        ax.set_xlabel("PPO update")
        ax.set_ylim(0, 9.3)
    axes[0].set_ylabel("mean level across environments")
    axes[1].legend(fontsize=9, loc="lower right")
    fig.suptitle("Phase 5 training: terrain curriculum level (hind_L4 runs start at level 4; "
                 "15-update moving average)", fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, out, "phase5_training_curriculum.png")


def plot_selection(out):
    s = json.load(open("logs/terrain_validation/hind_L4_select/summary.json"))["summary"]
    by_seed = defaultdict(list)
    for r in s.values():
        ck = r["checkpoint"]
        seed = ck.split("a1_hind_L4_s")[1][:2]
        it = int(ck.rsplit("ckpt_", 1)[1][:6])
        vals = [r["by_type"][t]["levels"][str(l)]["success_rate"] for t in ("hurdle", "step") for l in (3, 5, 6)]
        by_seed[seed].append((it, float(np.mean(vals))))
    fig, ax = plt.subplots(figsize=(10, 4.4))
    for seed, col in zip(("42", "43", "44"), (AQUA, ORANGE, BLUE)):
        pts = sorted(by_seed[seed])
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, marker="o", markersize=4, label=f"seed {seed}")
    ax.annotate("selected: seed 44, update 650", xy=(650, 0.85), xytext=(380, 0.97), fontsize=9, color=INK2,
                arrowprops=dict(arrowstyle="->", color=INK2))
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("checkpoint (PPO update)")
    ax.set_ylabel("success, hurdle + step L3/L5/L6")
    ax.set_title("Checkpoint selection: every run dips after the warm start and recovers near update 650",
                 loc="left", fontsize=12)
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    save(fig, out, "phase5_checkpoint_selection.png")


# --------------------------------------------------------------------------- Phases 3 and 4

FAMILIES = ("original", "gentle", "bearing", "wide", "random")


def family_counts(path, keys):
    c = defaultdict(lambda: [0, 0])
    for r in read_csv(path):
        if r["checkpoint"] in keys:
            for fam in (r["family"], "all"):
                c[(r["checkpoint"], fam)][0] += r["terminal"] == "success"
                c[(r["checkpoint"], fam)][1] += 1
    return c


def plot_phase3_families(out):
    c = family_counts("logs/waypoint_v2_validation/presentation_compare/episodes.csv", {P3_IT1, P3_IT2, P4})
    series = [(P3_IT1, "Phase 3 iteration 1 (before)", GRAY), (P3_IT2, "Phase 3 iteration 2 (after)", BLUE),
              (P4, "Phase 4 scan policy", AQUA)]
    cats = FAMILIES + ("all",)
    fig, ax = plt.subplots(figsize=(11, 4.4))
    w = 0.26
    x = np.arange(len(cats))
    for i, (key, name, col) in enumerate(series):
        vals, errs = [], []
        for f in cats:
            k, n = c[(key, f)]
            lo, hi = wilson(k, n)
            vals.append(k / n); errs.append((k / n - lo, hi - k / n))
        pos = x + (i - 1) * w
        ax.bar(pos, vals, w - 0.03, color=col, label=name, edgecolor=SURF, linewidth=2)
        ax.errorbar(pos, vals, yerr=np.clip(np.array(errs).T, 0, None), fmt="none", ecolor=INK2, elinewidth=1, capsize=3)
    k, n = c[(P3_IT1, "wide")]
    ax.text(x[3] - w, k / n + 0.13, f"{k / n:.2f}", ha="center", fontsize=10, color=INK, weight="bold")
    k, n = c[(P3_IT2, "wide")]
    ax.text(x[3], 1.04, f"{k / n:.2f}", ha="center", fontsize=10, color=INK, weight="bold")
    labels = ["original", "gentle (mirror)", "bearing ±30°", "wide ±1.2 m", "random (10)", "all 16 courses"]
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.12); ax.set_ylabel("course completion")
    ax.set_title("Phases 3–4: waypoint course completion by course family (seeds 40000+, 0.5–0.8 m/s, "
                 "95 % Wilson intervals)", loc="left", fontsize=12)
    ax.legend(fontsize=9, loc="upper left", bbox_to_anchor=(0, -0.1), ncol=3)
    fig.tight_layout()
    save(fig, out, "phase3_family_completion.png")


def plot_phase3_spec(out):
    """Completion at 0.4-0.8 vs 0.5-0.8 m/s: why the specification was narrowed."""
    def overall(path, key):
        k = n = 0
        for r in read_csv(path):
            if r["checkpoint"] == key:
                k += r["terminal"] == "success"; n += 1
        return k, n
    rows = []
    for key, name in ((P3_IT1, "Iteration 1"), (P3_IT2, "Iteration 2")):
        rows.append((name, overall("logs/waypoint_v2_validation/confirm_seed40000/episodes.csv", key),
                     overall("logs/waypoint_v2_validation/presentation_compare/episodes.csv", key)))
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(rows))
    for j, (lab, col) in enumerate((("0.4–0.8 m/s (original task)", YELLOW), ("0.5–0.8 m/s (gate specification)", BLUE))):
        vals = [r[1 + j][0] / r[1 + j][1] for r in rows]
        errs = [(v - wilson(*r[1 + j])[0], wilson(*r[1 + j])[1] - v) for v, r in zip(vals, rows)]
        pos = x + (j - 0.5) * 0.36
        ax.bar(pos, vals, 0.33, color=col, label=lab, edgecolor=SURF, linewidth=2)
        ax.errorbar(pos, vals, yerr=np.clip(np.array(errs).T, 0, None), fmt="none", ecolor=INK2, elinewidth=1, capsize=3)
        for p, v in zip(pos, vals):
            ax.text(p, 0.04, f"{v:.2f}", ha="center", fontsize=10, color="white", weight="bold")
    ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows])
    ax.set_ylim(0, 1.05); ax.set_ylabel("completion, 16-course suite")
    ax.set_title("Phase 3: completion by commanded-speed range (seeds 40000+)", loc="left", fontsize=12)
    ax.legend(fontsize=9, loc="upper left", bbox_to_anchor=(0, -0.12), ncol=2)
    fig.tight_layout()
    save(fig, out, "phase3_speed_spec.png")


def plot_phase3_validation_curve(out):
    s = json.load(open("logs/waypoint_v2_validation/warmstart_seed42/summary.json"))["summary"]
    runs = [("a1_waypoint_v2_ws_random_rv1", "random routes + v1 reward (chosen)", BLUE),
            ("a1_waypoint_v2_ws_fixed_rv1", "fixed course + v1 reward", AQUA),
            ("a1_waypoint_v2_ws_random_rv2", "random routes + v2 reward", ORANGE)]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
    ax = axes[0]
    base = s.get("a1_waypoint_v1/ckpt_003200", {}).get("completion")
    for prefix, name, col in runs:
        pts = sorted((int(k.rsplit("ckpt_", 1)[1]), v["completion"]) for k, v in s.items()
                     if k.split("/")[0] == prefix)
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, marker="o", markersize=4, label=name)
    if base is not None:
        ax.axhline(base, color=GRAY, linestyle="--", linewidth=1.5)
        ax.text(5, base + 0.02, f"iteration 1 warm start ({base:.2f})", fontsize=9, color=INK2)
    ax.set_ylim(0, 1.05); ax.set_xlabel("PPO update (warm start from iteration 1)")
    ax.set_ylabel("validation completion")
    ax.set_title("Validation completion per checkpoint (seeds 30000+, 0.4–0.8 m/s)", loc="left", fontsize=11)
    ax.legend(fontsize=9, loc="lower left")
    ax = axes[1]
    rows = [r for r in read_csv("logs/a1_waypoint_v2_ws_random_rv1/20261107_202740/training_log.csv")
            if r["nav_success_rate"] and r["nav_timeout_rate"]]
    it = [int(r["iteration"]) for r in rows]
    ax.plot(it, smooth([float(r["nav_success_rate"]) for r in rows], 25), color=BLUE, label="training success (stochastic)")
    ax.plot(it, smooth([float(r["nav_timeout_rate"]) for r in rows], 25), color=YELLOW, label="training timeout rate")
    ax.set_ylim(0, 1.05); ax.set_xlabel("PPO update")
    ax.set_ylabel("rate (25-update moving average)")
    ax.set_title("Training-time outcomes, chosen run", loc="left")
    ax.legend(fontsize=9, loc="upper right")
    fig.suptitle("Phase 3 iteration 2: deterministic validation vs stochastic training outcomes",
                 fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, out, "phase3_validation_vs_training.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="media/presentation/plots")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    style()
    cells = terrain_cells()
    plot_success_vs_level(cells, args.out)
    plot_heatmaps(cells, args.out)
    plot_heatmaps(cells, args.out, metric=1, name="phase5_crossing_heatmaps.png", what="crossing")
    plot_pooled(cells, args.out)
    plot_outcomes(cells, args.out)
    plot_training_levels(args.out)
    plot_selection(args.out)
    plot_phase3_families(args.out)
    plot_phase3_spec(args.out)
    plot_phase3_validation_curve(args.out)


if __name__ == "__main__":
    main()
