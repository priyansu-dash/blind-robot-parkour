#!/usr/bin/env python3
"""Report figures and tables for Phase 5+ (final gate and the segment progression).

Reads only stored evaluation results (no simulation):
  logs/terrain_validation/H_final*            final gate, seeds 50000+
  logs/waypoint_v2_validation/H_final_flat    final gate, flat route suite
  logs/terrain_validation/*_confirm*          confirmation runs, seeds 40000+
  logs/a1_O1_gap27, logs/a1_O2_gap27_adapt    training logs (curriculum levels)

    python phase_5_plus/scripts/make_report_figures.py --out media/final_report
"""
import argparse
import csv
import glob
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TV = "logs/terrain_validation"
WV = "logs/waypoint_v2_validation"
TYPES = ("hurdle", "step", "gap")
SIZE = {"hurdle": "height", "step": "height", "gap": "width"}

# Categorical palette, fixed order (validated reference palette, light mode).
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED, GRID, SURFACE = "#0f172a", "#475569", "#e2e8f0", "#ffffff"

FINAL = "a1_K1_hind5/ckpt_001000"
POLICIES = [  # label in results -> (display name, color, marker)
    (FINAL, "Final policy (K1/1000)", BLUE, "o"),
    ("a1_A1_priv_s42/ckpt_000400", "Segment A (privileged critic)", ORANGE, "s"),
    ("a1_hind_L4_s44/ckpt_000650", "Phase 5 start (s44/650)", AQUA, "D"),
    ("zero_residual_cpg", "Gait generator only", YELLOW, "^"),
]


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "legend.frameon": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.dpi": 200, "savefig.bbox": "tight",
    })


def load(name):
    with open(os.path.join(TV, name, "summary.json")) as f:
        return json.load(f)["summary"]


def find(summary, key):
    for label, v in summary.items():
        if key in label:
            return v
    raise KeyError(key)


def cell(v, kind, level):
    return v["by_type"][kind]["levels"][str(level)]


def mean_success(v, levels):
    return float(np.mean([cell(v, k, l)["success_rate"] for k in TYPES for l in levels]))


def route(name, key):
    with open(os.path.join(WV, name, "summary.json")) as f:
        s = json.load(f)
    s = s.get("summary", s)
    for label, v in s.items():
        if isinstance(v, dict) and key in label:
            return v["completion"]
    return None


def save(fig, out, name):
    path = os.path.join(out, name)
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


# ----------------------------------------------------------------------------- figures

def fig_gate_success_vs_level(out):
    s = load("H_final")
    levels = [0, 3, 6, 9]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, kind in zip(axes, TYPES):
        for key, name, color, marker in POLICIES:
            v = find(s, key)
            y = [cell(v, kind, l)["success_rate"] for l in levels]
            ci = [cell(v, kind, l)["cross_wilson95"] for l in levels]   # crossing CI, shown for context
            sizes = [cell(v, kind, l)["size_m"] * 100 for l in levels]
            ax.plot(levels, y, color=color, marker=marker, markersize=6, linewidth=2, label=name,
                    markeredgecolor=SURFACE, markeredgewidth=1.5)
        ax.set_title(f"{kind.capitalize()}")
        ax.set_xticks(levels)
        ax.set_xticklabels([f"L{l}\n{sz:.0f} cm" for l, sz in zip(levels, sizes)])
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel(f"Level ({SIZE[kind]})")
    axes[0].set_ylabel("Success rate")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.16))
    fig.suptitle("Final gate: success vs obstacle level (seeds 50000+, 40 episodes per cell, 0.5–0.8 m/s)",
                 color=INK, fontsize=12, fontweight="bold", y=1.02)
    save(fig, out, "fig1_gate_success_vs_level.png")


def fig_final_heatmaps(out):
    sets = [("H_final", [0, 3, 6, 9], "0.5–0.8 m/s"), ("H_final_lvlcmd", [0, 3, 6, 9], "level-tied speed"),
            ("H_final_v16", [6, 7, 8, 9], "fixed 1.6 m/s")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.0), gridspec_kw=dict(wspace=0.35))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#eef4fc", "#2a78d6", "#0b3d7a"])
    for ax, (name, levels, title) in zip(axes, sets):
        v = find(load(name), FINAL)
        m = np.array([[cell(v, k, l)["success_rate"] for l in levels] for k in TYPES])
        im = ax.imshow(m, cmap=cmap, vmin=0.5, vmax=1, aspect="auto")
        for i in range(len(TYPES)):
            for j in range(len(levels)):
                ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=10,
                        color=SURFACE if m[i, j] > 0.8 else INK)
        ax.set_xticks(range(len(levels)), [f"L{l}" for l in levels])
        ax.set_yticks(range(len(TYPES)), [k.capitalize() for k in TYPES])
        ax.set_title(title)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)
    cb.set_label("Success rate (scale 0.5-1.0)", color=MUTED)
    fig.suptitle("Final policy success by obstacle and level (final gate, seeds 50000+)",
                 color=INK, fontsize=12, fontweight="bold", y=1.04)
    save(fig, out, "fig2_final_success_heatmaps.png")


MILESTONES = [  # (confirmation dir, label key, display name)
    ("A_confirm", "a1_hind_L4_s44/ckpt_000650", "Phase 5 start\n(s44/650)"),
    ("B_confirm", "a1_A1_priv_s42/ckpt_000400", "A: privileged\ncritic"),
    ("B_confirm", "a1_B0_ctrl_s42/ckpt_000250", "B: 256 envs\n(B0)"),
    ("B5C_confirm", "a1_C3_gapdemote_s43/ckpt_000650", "B5 + C\n(C3)"),
    ("DE_confirm", "a1_D1_prior_s43/ckpt_000700", "D: slow-cmd\nfix (D1)"),
    ("O2_confirm", "a1_O2_gap27_adapt/ckpt_008000", "G: adaptive\nlevels (O2)"),
    ("Hfix_confirm", "a1_H2_stumble_clear/ckpt_002500", "Scrape fix 1\n(H2)"),
    ("K_confirm", FINAL, "Scrape fix 2\n(K1, final)"),
]


def milestone_rows():
    rows = []
    for d, key, name in MILESTONES:
        v = find(load(d), key)
        rows.append(dict(name=name.replace("\n", " "), short=name, dir=d,
                         **{k: float(np.mean([cell(v, k, l)["success_rate"] for l in (0, 3, 6, 9)])) for k in TYPES},
                         obstacle=mean_success(v, (0, 3, 6, 9))))
    return rows


def fig_progression(out, rows):
    fig, ax = plt.subplots(figsize=(11, 3.8))
    x = np.arange(len(rows))
    for k, color, off in (("hurdle", ORANGE, -0.27), ("step", AQUA, 0.0), ("gap", YELLOW, 0.27)):
        ax.bar(x + off, [r[k] for r in rows], width=0.25, color=color, label=k.capitalize(),
               edgecolor=SURFACE, linewidth=1.5)
    ax.plot(x, [r["obstacle"] for r in rows], color=BLUE, marker="o", linewidth=2, markersize=7,
            markeredgecolor=SURFACE, markeredgewidth=1.5, label="Mean (obstacle)")
    for i, r in enumerate(rows):
        if i in (0, len(rows) - 1) or r["obstacle"] - rows[i - 1]["obstacle"] > 0.08:
            ax.annotate(f"{r['obstacle']:.2f}", (i, r["obstacle"]), textcoords="offset points", xytext=(0, 9),
                        ha="center", color=INK, fontsize=9, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.15", fc=SURFACE, ec="none", alpha=0.9))
    ax.set_xticks(x, [r["short"] for r in rows], fontsize=8.5)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Success rate (levels 0/3/6/9)")
    ax.legend(loc="upper left", ncol=4)
    ax.set_title("Progression over segments A–H (confirmation seeds 40000+, 0.5–0.8 m/s)", loc="left")
    save(fig, out, "fig3_progression.png")


def fig_speed(out):
    """Contacts, falls and success at 1.6 m/s for the last three policies (confirmation seeds)."""
    runs = [("O2_confirm_v16", "a1_O2_gap27_adapt/ckpt_008000", "Before scrape fix\n(O2/8000)"),
            ("Hfix_confirm_v16", "a1_H2_stumble_clear/ckpt_002500", "Scrape fix 1\n(H2/2500)"),
            ("K_confirm_v16", FINAL, "Scrape fix 2\n(K1/1000, final)")]
    names, contacts, falls, succ_hs, succ_gap = [], [], [], [], []
    for d, key, name in runs:
        v = find(load(d), key)
        hs = [cell(v, k, l) for k in ("hurdle", "step") for l in (6, 7, 8, 9)]
        names.append(name)
        contacts.append(np.mean([c["jump"]["riser_hits"] or 0 for c in hs]))
        falls.append(np.mean([c["fall_rate"] for c in hs]))
        succ_hs.append(np.mean([c["success_rate"] for c in hs]))
        succ_gap.append(np.mean([cell(v, "gap", l)["success_rate"] for l in (6, 7, 8, 9)]))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), gridspec_kw=dict(wspace=0.3))
    x = np.arange(len(runs))
    for ax, vals, title, fmt in ((axes[0], contacts, "Face contacts / episode", "{:.2f}"),
                                 (axes[1], [100 * f for f in falls], "Falls (%)", "{:.1f}")):
        ax.bar(x, vals, color=BLUE, width=0.55, edgecolor=SURFACE)
        for i, val in enumerate(vals):
            ax.annotate(fmt.format(val), (i, val), textcoords="offset points", xytext=(0, 4), ha="center",
                        color=INK, fontsize=9)
        ax.set_xticks(x, names, fontsize=8.5)
        ax.set_title(title, loc="left")
        ax.set_ylim(0, max(vals) * 1.25)
    ax = axes[2]
    ax.bar(x - 0.15, succ_hs, width=0.3, color=ORANGE, label="Hurdle + step", edgecolor=SURFACE)
    ax.bar(x + 0.15, succ_gap, width=0.3, color=YELLOW, label="Gap", edgecolor=SURFACE)
    ax.set_xticks(x, names, fontsize=8.5)
    ax.set_ylim(0, 1.15)
    ax.set_title("Success, levels 6–9", loc="left")
    ax.legend(loc="upper left", ncol=2)
    fig.suptitle("Hurdles and steps at 1.6 m/s, levels 6–9 (confirmation seeds 40000+, 40 episodes per cell)",
                 color=INK, fontsize=12, fontweight="bold", y=1.04)
    save(fig, out, "fig4_scrape_fix_at_speed.png")


def fig_curriculum(out):
    runs = [("logs/a1_O1_gap27", "O1: per-environment curriculum", ORANGE),
            ("logs/a1_O2_gap27_adapt", "O2: adaptive level windows", BLUE)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    for d, name, color in runs:
        f = sorted(glob.glob(os.path.join(d, "*", "*.csv")))[0]
        rows = list(csv.DictReader(open(f)))
        it = np.array([int(r["iteration"]) for r in rows])
        for ax, kind in zip(axes, TYPES):
            col = f"terrain_{kind}_level"
            ok = np.array([r[col] != "" for r in rows])
            y = np.array([float(r[col]) for r in rows if r[col] != ""])
            k = 50
            ys = np.convolve(y, np.ones(k) / k, mode="valid")
            ax.plot(it[ok][k - 1:], ys, color=color, linewidth=2, label=name)
            ax.set_title(kind.capitalize())
            ax.set_xlabel("Training update")
    axes[0].set_ylabel("Mean training level (0–9)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("Training curriculum level in the two 3-hour runs (50-update moving average)",
                 color=INK, fontsize=12, fontweight="bold", y=1.03)
    save(fig, out, "fig5_curriculum_levels.png")


# ----------------------------------------------------------------------------- tables

def fmt_ci(c):
    lo, hi = c["cross_wilson95"]
    return f"{c['success_rate']:.2f}"


def tables(out, rows):
    lines = ["# Phase 5+ result tables", "",
             "All success rates are deterministic evaluations, 40 episodes per cell. Gate = reserved seeds 50000+ "
             "(run once); confirmation = seeds 40000+. Levels: hurdle and step height 3-20 cm, gap width 5-40 cm.", ""]
    s = load("H_final")
    # Table 1
    lines += ["## Table 1. Final gate, 0.5-0.8 m/s (seeds 50000+)", "",
              "| policy | flat | hurdle | step | gap | obstacle mean | hurdle+step L6-9 | flat route suite | contacts / ep (hurdle, step) | falls (hurdle, step) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    csv_rows = []
    for key, name, _, _ in POLICIES:
        v = find(s, key)
        ob = mean_success(v, (0, 3, 6, 9))
        l69 = np.mean([cell(v, k, l)["success_rate"] for k in ("hurdle", "step") for l in (6, 9)])
        hs = [cell(v, k, l) for k in ("hurdle", "step") for l in (0, 3, 6, 9)]
        rt = route("H_final_flat", key if key != "zero_residual_cpg" else "a1_waypoint_scan_flat")
        flat = v["by_type"]["flat"]["success_rate"]
        rt_s = f"{rt:.2f}" if rt is not None else "-"
        if key == "zero_residual_cpg":
            rt_s += " (flat parent)"
        ty = {k: v["by_type"][k]["success_rate"] for k in TYPES}
        lines.append(f"| {name} | {flat:.2f} | {ty['hurdle']:.2f} | {ty['step']:.2f} | {ty['gap']:.2f} | **{ob:.3f}** | "
                     f"{l69:.2f} | {rt_s} | {np.mean([c['jump']['riser_hits'] or 0 for c in hs]):.2f} | "
                     f"{100 * np.mean([c['fall_rate'] for c in hs]):.1f} % |")
        for k in TYPES:
            for l in (0, 3, 6, 9):
                c = cell(v, k, l)
                csv_rows.append(dict(table="gate_0.5-0.8", policy=name, type=k, level=l, size_m=c["size_m"],
                                     success=c["success_rate"], cross=c["cross_rate"], fall=c["fall_rate"],
                                     contacts=c["jump"]["riser_hits"]))
    # Table 2: per level
    lines += ["", "## Table 2. Final gate per level, 0.5-0.8 m/s (success rate, L0 / L3 / L6 / L9)", "",
              "| policy | hurdle | step | gap |", "|---|---|---|---|"]
    for key, name, _, _ in POLICIES:
        v = find(s, key)
        lines.append(f"| {name} | " + " | ".join(
            " / ".join(f"{cell(v, k, l)['success_rate']:.2f}" for l in (0, 3, 6, 9)) for k in TYPES) + " |")
    sizes = {k: " / ".join(f"{cell(find(s, FINAL), k, l)['size_m'] * 100:.0f}" for l in (0, 3, 6, 9)) for k in TYPES}
    lines.append(f"| *size (cm)* | *{sizes['hurdle']}* | *{sizes['step']}* | *{sizes['gap']}* |")
    # Table 3: final policy under three speed settings
    lines += ["", "## Table 3. Final policy (K1/1000) under three speed settings, final gate", "",
              "| setting | levels | hurdle | step | gap | obstacle mean | contacts / ep | falls |",
              "|---|---|---|---|---|---|---|---|"]
    for d, levels, title in (("H_final", (0, 3, 6, 9), "0.5-0.8 m/s"), ("H_final_lvlcmd", (0, 3, 6, 9), "level-tied speed"),
                             ("H_final_v16", (6, 7, 8, 9), "fixed 1.6 m/s")):
        v = find(load(d), FINAL)
        hs = [cell(v, k, l) for k in ("hurdle", "step") for l in levels]
        lines.append(f"| {title} | {'/'.join(map(str, levels))} | " + " | ".join(
            " / ".join(f"{cell(v, k, l)['success_rate']:.2f}" for l in levels) for k in TYPES) +
            f" | **{mean_success(v, levels):.3f}** | {np.mean([c['jump']['riser_hits'] or 0 for c in hs]):.2f} | "
            f"{100 * np.mean([c['fall_rate'] for c in hs]):.1f} % |")
        for k in TYPES:
            for l in levels:
                c = cell(v, k, l)
                csv_rows.append(dict(table=f"final_{title}", policy="Final policy (K1/1000)", type=k, level=l,
                                     size_m=c["size_m"], success=c["success_rate"], cross=c["cross_rate"],
                                     fall=c["fall_rate"], contacts=c["jump"]["riser_hits"]))
    # Table 4: progression
    lines += ["", "## Table 4. Progression over segments (confirmation seeds 40000+, 0.5-0.8 m/s, levels 0/3/6/9)", "",
              "| step | hurdle | step | gap | obstacle mean | source |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['name']} | {r['hurdle']:.2f} | {r['step']:.2f} | {r['gap']:.2f} | **{r['obstacle']:.3f}** | `{r['dir']}` |")
    # Table 5: jump metrics
    lines += ["", "## Table 5. Crossing style of the final policy (final gate, 0.5-0.8 m/s)", "",
              "| cell | approach speed (m/s) | peak base height over top (m) | all feet airborne (% ep) | contacts / ep |",
              "|---|---|---|---|---|"]
    v = find(s, FINAL)
    for k in TYPES:
        for l in (6, 9):
            j = cell(v, k, l)["jump"]
            f = lambda x, p: "-" if x is None else format(x, p)
            lines.append(f"| {k} L{l} | {f(j['approach_speed'], '.2f')} | {f(j['peak_over_top'], '.3f')} | "
                         f"{f(None if j['flight_rate'] is None else 100 * j['flight_rate'], '.0f')} | {f(j['riser_hits'], '.2f')} |")
    lines += ["", "Notes: 'success' = all three course goals reached; 'contacts' = onsets of any robot part touching "
              "a near-vertical obstacle face. The flat route suite is 16 courses x 40 episodes. The gait-generator "
              "baseline has no route-suite entry of its own; its row shows the flat-ground parent policy instead. "
              "Approach speed in Table 5 exceeds the 0.5-0.8 m/s command: the policy speeds up before obstacles "
              "(it was trained with level-tied commands) and slows again after them.", "",
              "## Figure captions", "",
              "- **fig1_gate_success_vs_level.png**: success vs obstacle level on the reserved seeds for the final policy, "
              "the segment A winner, the Phase 5 starting policy and the gait generator alone.",
              "- **fig2_final_success_heatmaps.png**: final policy success per obstacle and level under three speed "
              "settings (colour scale 0.5-1.0).",
              "- **fig3_progression.png**: mean success over hurdle, step and gap after each segment (confirmation seeds).",
              "- **fig4_scrape_fix_at_speed.png**: hurdle/step contacts, falls and success at 1.6 m/s before and after the "
              "two hind-leg fixes; gap success is unchanged.",
              "- **fig5_curriculum_levels.png**: training level per obstacle type in the two 3-hour runs. With the "
              "per-environment rule (O1) hurdle and step levels saturate at 9 and gap levels oscillate; the adaptive "
              "window (O2) keeps every type near the level it passes about 65 % of the time. O1 ended at obstacle "
              "success 0.83 (selection) against 0.91 for O2.", ""]
    with open(os.path.join(out, "tables.md"), "w") as f:
        f.write("\n".join(lines))
    print("wrote", os.path.join(out, "tables.md"))
    with open(os.path.join(out, "tables.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader(); w.writerows(csv_rows)
    print("wrote", os.path.join(out, "tables.csv"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="media/final_report")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    style()
    rows = milestone_rows()
    fig_gate_success_vs_level(args.out)
    fig_final_heatmaps(args.out)
    fig_progression(args.out, rows)
    fig_speed(args.out)
    fig_curriculum(args.out)
    tables(args.out, rows)


if __name__ == "__main__":
    main()
