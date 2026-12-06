#!/usr/bin/env python
# =============================================================================
# One figure per SDOH variable: probe-predicted distribution for Black and White patients,
# before (dashed / hollow) vs after (solid / filled) steering, for ONE steering config (--show,
# default L18_lam0.3 = the chosen setting). --all_configs draws the layer x lambda grid instead.
#
#   continuous (ADI, SVI 1-4, SVI overall) -> density of the predicted value
#   categorical (education 0-4)            -> predicted share in each category
#                                             (mean of the multinomial probe's class probabilities)
#   binary (smoking, alcohol, food)        -> predicted share "Yes" (mean predicted probability)
#
#   --all_configs layout: rows = steering layer, columns = lambda; last column = observed and
#   race word removed.
#
# Input : sdoh_probe/{outcome}/sdoh_distributions.csv   (aggregated; written by probe_sdoh.py)
# Output: sdoh_probe/{outcome}/dist_figures/fig_dist_main.png  (education, ADI, SVI overall, food
#         insecurity in one row; --singles adds fig_dist_{variable}.png for every variable)
#
# probe_sdoh.py calls this at the end. To redraw from the csv alone (e.g. on the Mac):
#   python plot_sdoh_dists.py --csv result/ckd/gatortronS/steering_probes/learned_cls_last/steering_probe_distributions.csv --show L18_lam0.3
# =============================================================================
import argparse
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch

C = {"Black": "#2a78d6", "White": "#eb6834"}
TINT = {"Black": "#d5e5f7", "White": "#fbe0d2"}
INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
LABELS = {
    "education": "Education (highest reported)",
    "adi": "Area Deprivation Index (ADI)",
    "svi_ses": "SVI theme 1: socioeconomic status",
    "svi_household": "SVI theme 2: household characteristics",
    "svi_minority": "SVI theme 3: racial/ethnic minority status",
    "svi_housing": "SVI theme 4: housing type & transportation",
    "svi_overall": "SVI overall",
    "current_smoker": "Current smoker",
    "alcohol_use": "Alcohol use",
    "food_insecure": "Food insecurity (high-risk screen)",
    "outcome": "Outcome head: predicted risk",
    "race": "Race probe: P(Black)",
    "race_proxy": "Race probe (trained without race word): P(Black)",
}
# font sizes / layout (use_paper_style() switches to a 5.5-inch-wide version for the manuscript)
FS = {"title": 8.5, "label": 7.5, "tick": 7, "annot": 7.5, "bar": 7, "legend": 8.5}
LAYOUT = {"panel_w": 3.5, "panel_h": 3.0, "leg_w": 2.0, "means_short": False, "lw": 1.0, "ms": 4.5,
          "bar_labels": True, "leg_steer": "steered", "leg_none": "no steering"}
XLAB = {"adi": "Predicted national percentile (higher = more deprived)"}
XLAB_SVI = "Predicted percentile (0–1, higher = more vulnerable)"
SHORT = {"<HS": "<HS", "HS/GED": "HS/\nGED", "Some college/assoc.": "Some coll./\nassoc.",
         "Bachelor's": "Bach-\nelor's", "Graduate/prof.": "Grad./\nprof."}
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": AXIS, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.labelcolor": INK2})


def style(ax, grid="y"):
    ax.grid(axis=grid, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)


def parse(c):
    m = re.match(r"L(\d+)_lam([\d.]+)$", c)
    return (int(m.group(1)), float(m.group(2))) if m else None


def draw_cont(ax, D, before, after, groups=("Black", "White")):
    for g in groups:
        for cond, ls, lw in [(before, (0, (3, 2)), 1.3), (after, "-", 1.8)]:
            if cond is None:
                continue
            lw = lw * LAYOUT["lw"]
            d = D[(D["condition"] == cond) & (D["group"] == g)]
            if not d.empty:
                v = d["value"].to_numpy()
                if cond != "observed":                  # light smoothing of the predicted densities
                    v = np.convolve(np.pad(v, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
                ax.plot((d["x_left"] + d["x_right"]) / 2, v, color=C[g], ls=ls, lw=lw)


def draw_cat(ax, D, before, after, cats, labels):
    x = np.arange(len(cats))
    conds = [(g, cond, filled) for g in ("Black", "White") for cond, filled in [(before, False), (after, True)]
             if cond is not None]
    w = 0.8 / len(conds)
    for k, (g, cond, filled) in enumerate(conds):
        d = D[(D["condition"] == cond) & (D["group"] == g)].set_index("category")["value"].reindex(cats)
        ax.bar(x - 0.4 + w * (k + 0.5), d.to_numpy(), width=w * 0.88, color=C[g] if filled else TINT[g],
               edgecolor=C[g], linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT.get(l, l) for l in labels], fontsize=7)


def draw_cat_line(ax, D, before, after, cats, labels):
    """Ordered categories as a density-like curve: a shape-preserving (PCHIP) curve through the
    predicted share of each category; dots mark the categories themselves."""
    from scipy.interpolate import PchipInterpolator
    x = np.arange(len(cats))
    xf = np.linspace(0, len(cats) - 1, 200)
    for g in ("Black", "White"):
        for cond, ls, lw, mfc in [(before, (0, (3, 2)), 1.3, "white"), (after, "-", 1.8, C[g])]:
            if cond is None:
                continue
            v = D[(D["condition"] == cond) & (D["group"] == g)].set_index("category")["value"].reindex(cats)
            v = v.to_numpy(dtype=float)
            ok = ~np.isnan(v)
            if ok.sum() >= 2:
                ax.plot(xf, np.clip(PchipInterpolator(x[ok], v[ok])(xf), 0, None), color=C[g], ls=ls,
                        lw=lw * LAYOUT["lw"])
            ax.plot(x[ok], v[ok], "o", ms=LAYOUT["ms"], color=C[g], mfc=mfc, mew=1.1 * LAYOUT["lw"], zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT.get(l, l) for l in labels], fontsize=FS["tick"])
    ax.set_xlim(-0.3, len(cats) - 0.7)


def plot_target_grid(D, target, out_png, outcome):
    D = D[D["target"] == target]
    kind = D["kind"].iloc[0]
    steer = sorted({p for p in map(parse, D["condition"].unique()) if p})
    layers = sorted({l for l, _ in steer})
    lams = sorted({lam for _, lam in steer})
    nr, nc = len(layers), len(lams) + 1
    fig, axes = plt.subplots(nr, nc, figsize=(2.85 * nc, 2.25 * nr + 1.1), squeeze=False)
    cats = labels = None
    if kind != "cont":
        cl = D[["category", "category_label"]].drop_duplicates().sort_values("category")
        cl = cl[cl["category"] == 1] if kind == "bin" else cl
        cats, labels = cl["category"].tolist(), cl["category_label"].tolist()

    def panel(ax, before, after, title):
        style(ax)
        if kind == "cont":
            draw_cont(ax, D, before, after)
        elif kind == "cat":
            draw_cat_line(ax, D, before, after, cats, labels)
        else:
            draw_cat(ax, D, before, after, cats, labels)
        ax.set_title(title, loc="left", fontsize=8.5, color=INK)

    pred_axes = []
    for i, L in enumerate(layers):
        for j, lam in enumerate(lams):
            ax = axes[i, j]
            cfg = f"L{L}_lam{lam:g}"
            if cfg not in set(D["condition"]):
                ax.axis("off")
                continue
            panel(ax, "none", cfg, f"Layer {L}, λ={lam:g}")
            pred_axes.append(ax)
    # last column: race word removed, observed
    panel(axes[0, -1], "none", "race_removed", "Race word removed")
    pred_axes.append(axes[0, -1])
    if nr > 1:
        ax = axes[1, -1]
        style(ax)
        if kind == "cont":
            draw_cont(ax, D, None, "observed")
        elif kind == "cat":
            draw_cat_line(ax, D, None, "observed", cats, labels)
        else:
            draw_cat(ax, D, None, "observed", cats, labels)
        ax.set_title("Observed (true values)", loc="left", fontsize=8.5, color=INK)
        for r in range(2, nr):
            axes[r, -1].axis("off")

    # shared scales across all prediction panels so they can be compared
    if kind == "cont":
        p = D[D["condition"] != "observed"]
        lo, hi = p["x_left"].min(), p["x_right"].max()
        ymax = p["value"].max() * 1.08
        for ax in pred_axes:
            ax.set_xlim(lo, hi)
            ax.set_ylim(0, ymax)
            ax.set_yticks([])
        if nr > 1:
            axes[1, -1].set_yticks([])
    else:
        ymax = D[D["category"].isin(cats)]["value"].max() * 1.15      # only the categories shown
        for ax in pred_axes + ([axes[1, -1]] if nr > 1 else []):
            ax.set_ylim(0, ymax)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        for i in range(nr):
            axes[i, 0].set_ylabel("Predicted share" + (" (Yes)" if kind == "bin" else ""))

    if kind == "cont":
        handles = [Line2D([], [], color=C["Black"], lw=1.3, ls=(0, (3, 2)), label="Black, no steering"),
                   Line2D([], [], color=C["Black"], lw=1.8, label="Black, after steering"),
                   Line2D([], [], color=C["White"], lw=1.3, ls=(0, (3, 2)), label="White, no steering"),
                   Line2D([], [], color=C["White"], lw=1.8, label="White, after steering")]
        note = ("Density of the probe-predicted value (x-axis shared by all prediction panels). "
                "'Race word removed' panel: solid = race word removed. Observed panel: true values, own x-axis.")
    else:
        handles = [Patch(facecolor=TINT["Black"], edgecolor=C["Black"], label="Black, no steering"),
                   Patch(facecolor=C["Black"], edgecolor=C["Black"], label="Black, after steering"),
                   Patch(facecolor=TINT["White"], edgecolor=C["White"], label="White, no steering"),
                   Patch(facecolor=C["White"], edgecolor=C["White"], label="White, after steering")]
        note = ("Bar = mean predicted probability of the category (expected share). "
                "'Race word removed' panel: filled = race word removed. Observed panel: true shares.")
    H = fig.get_figheight()
    fig.text(0.01, 1 - 0.1 / H, f"{outcome}: {LABELS.get(target, target)} — predicted by a frozen probe, "
             "before vs after steering", ha="left", va="top", fontsize=11.5, fontweight="bold", color=INK)
    fig.legend(handles=handles, loc="upper left", ncol=4, bbox_to_anchor=(0.005, 1 - 0.36 / H), frameon=False,
               fontsize=8)
    fig.text(0.01, 0.06 / H, note, fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.22 / H, 1, 1 - 0.72 / H), h_pad=1.2)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def nice(cfg):
    p = parse(cfg)
    return f"layer {p[0]}, λ={p[1]:g}" if p else cfg


def panel_single(ax, D, target, show, means=None, title=None):
    """Black / White, before (dashed or hollow) vs after (solid or filled) steering with `show`."""
    d = D[D["target"] == target]
    kind = d["kind"].iloc[0]
    style(ax)
    if kind == "cont":
        draw_cont(ax, d, "none", show)
        ax.set_yticks([])
        top = d[d["condition"].isin(["none", show])]["value"].max()
        ax.set_ylim(0, top * 1.45)                    # headroom for the means text
        ax.set_xlabel(XLAB.get(target, XLAB_SVI if target.startswith("svi") else ""), fontsize=FS["label"])
        if means is not None:                        # group means before -> after
            m = means.set_index(["target", "condition"])
            if (target, "none") in m.index and (target, show) in m.index:
                txt = []
                for g, col in [("Black", "mean_black"), ("White", "mean_white")]:
                    b0, b1 = m.loc[(target, "none"), col], m.loc[(target, show), col]
                    fmt = ".1f" if abs(b0) > 5 else ".2f"
                    txt.append(f"{g[0] if LAYOUT['means_short'] else g + ' mean'} {b0:{fmt}} → {b1:{fmt}}")
                ax.text(0.98, 0.97, "\n".join(txt), transform=ax.transAxes, ha="right", va="top", fontsize=FS["annot"],
                        color=INK2)
    elif kind == "cat":
        cl = d[["category", "category_label"]].drop_duplicates().sort_values("category")
        draw_cat_line(ax, d, "none", show, cl["category"].tolist(), cl["category_label"].tolist())
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, steps=[1, 2, 5, 10]))
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_ylabel("Predicted share")
    else:                                            # binary: x = race, bars = before / after, share "Yes"
        x = np.arange(2)
        for k, (cond, filled) in enumerate([("none", False), (show, True)]):
            for i, g in enumerate(["Black", "White"]):
                v = d[(d["condition"] == cond) & (d["group"] == g) & (d["category"] == 1)]["value"]
                if v.empty:
                    continue
                v = float(v.iloc[0])
                xx = x[i] - 0.19 + 0.38 * k
                ax.bar(xx, v, width=0.34, color=C[g] if filled else TINT[g], edgecolor=C[g],
                       linewidth=0.9 * LAYOUT["lw"])
                if LAYOUT["bar_labels"]:
                    ax.annotate(f"{v:.1%}", (xx, v), textcoords="offset points", xytext=(0, 2), ha="center",
                                fontsize=FS["bar"], color=INK2)
        ax.set_xticks(x)
        ax.set_xticklabels(["Black", "White"])
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, steps=[1, 2, 5, 10]))
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_ylabel("Predicted share: Yes" if LAYOUT["bar_labels"] else "Predicted share")
    ax.set_title(title or LABELS.get(target, target), loc="left", fontsize=FS["title"], color=INK)
    ax.tick_params(labelsize=FS["tick"])
    ax.yaxis.label.set_size(FS["label"])
    return kind


def legend_handles(kinds):
    """Returns (handles, labels); each entry shows the curve style and/or the bar style it stands for."""
    hs, ls = [], []
    for g in ("Black", "White"):
        for steered in (False, True):
            parts = []
            if kinds & {"cont", "cat"}:
                parts.append(Line2D([], [], color=C[g], lw=(1.8 if steered else 1.3) * LAYOUT["lw"],
                                    ls="-" if steered else (0, (3, 2)), marker="o" if kinds == {"cat"} else None,
                                    ms=LAYOUT["ms"], mfc=C[g] if steered else "white"))
            if "bin" in kinds:
                parts.append(Patch(facecolor=C[g] if steered else TINT[g], edgecolor=C[g], linewidth=0.9 * LAYOUT["lw"]))
            hs.append(tuple(parts))
            ls.append(f"{g}, {LAYOUT['leg_steer'] if steered else LAYOUT['leg_none']}")
    return hs, ls


NOTES = {"cont": "Curve = density of the probe-predicted value (all patients in the cohort, out-of-fold).",
         "cat": "Dot = mean predicted probability of each category (multinomial probe) = expected share; "
                "curve = smooth line through the dots.",
         "bin": "Bar = mean predicted probability of 'Yes' = expected share."}


def right_legend(fig, kinds):
    hs, ls = legend_handles(kinds)
    W, lw = fig.get_figwidth(), LAYOUT["leg_w"]
    fig.legend(hs, ls, handler_map={tuple: HandlerTuple(ndivide=None)}, loc="center left",
               bbox_to_anchor=(1 - (lw - 0.05) / W, 0.5), ncol=1, frameon=False, fontsize=FS["legend"],
               handlelength=3.2 if lw > 1.5 else 2.4, labelspacing=1.0 if lw > 1.5 else 0.8)
    return 1 - lw / W                             # right edge for tight_layout


def use_paper_style():
    """Manuscript version: 5.5 in wide (NeurIPS text width), small fonts, short labels."""
    FS.update({"title": 6.5, "label": 5.5, "tick": 5, "annot": 5, "bar": 5, "legend": 5.8})
    LAYOUT.update({"panel_w": 1.1, "panel_h": 1.55, "leg_w": 1.1, "means_short": True, "lw": 0.6, "ms": 2.4,
                   "bar_labels": False, "leg_steer": "steered", "leg_none": "unsteered"})
    XLAB.update({"adi": "Predicted ADI percentile"})
    globals()["XLAB_SVI"] = "Predicted SVI percentile"
    SHORT.update({"HS/GED": "HS", "Some college/assoc.": "Coll", "Bachelor's": "BA", "Graduate/prof.": "Grad"})
    LABELS.update({"education": "Education", "adi": "ADI", "svi_overall": "SVI overall",
                   "food_insecure": "Food insecurity"})
    plt.rcParams.update({"font.size": 6, "axes.linewidth": 0.6, "xtick.major.width": 0.5,
                         "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2})


def plot_single(D, target, show, out_png, outcome, means=None):
    fig, ax = plt.subplots(figsize=(4.4 + LAYOUT["leg_w"], 3.4))
    kind = panel_single(ax, D, target, show, means)
    fig.tight_layout(rect=(0, 0, right_legend(fig, {kind}), 1))
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


MAIN_TARGETS = ["education", "adi", "svi_overall", "food_insecure"]


def plot_overview(D, show, out_png, outcome, means=None, targets=None, ncol=None):
    targets = [t for t in (targets or list(dict.fromkeys(D["target"]))) if t in set(D["target"])]
    ncol = ncol or len(targets)
    nrow = int(np.ceil(len(targets) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(LAYOUT["panel_w"] * ncol + LAYOUT["leg_w"], LAYOUT["panel_h"] * nrow),
                             squeeze=False)
    kinds = set()
    for i, t in enumerate(targets):
        kinds.add(panel_single(axes[i // ncol, i % ncol], D, t, show, means))
    for j in range(len(targets), nrow * ncol):
        axes[j // ncol, j % ncol].axis("off")
    pad = 1.6 if LAYOUT["panel_w"] > 2 else 0.6
    fig.tight_layout(rect=(0, 0, right_legend(fig, kinds), 1), h_pad=pad, w_pad=pad, pad=0.3)
    fig.savefig(out_png, dpi=300 if out_png.endswith(".png") and LAYOUT["panel_w"] < 2 else 180)
    plt.close(fig)


def plot_all(csv, out_dir=None, outcome=None, show="L18_lam0.3", all_configs=False, targets=None, singles=False,
             paper=False):
    D = pd.read_csv(csv)
    out_dir = out_dir or os.path.join(os.path.dirname(csv), "dist_figures")
    outcome = outcome or os.path.basename(os.path.dirname(os.path.abspath(csv))).upper()
    sp = [os.path.join(os.path.dirname(csv), f) for f in ("steering_probe_summary.csv", "sdoh_shift_summary.csv")]
    sp = [f for f in sp if os.path.exists(f)]
    means = pd.read_csv(sp[0]) if sp else None
    os.makedirs(out_dir, exist_ok=True)
    if show not in set(D["condition"]):
        raise SystemExit(f"--show {show} not in {sorted(set(D['condition']))}")
    targets = targets or MAIN_TARGETS
    if paper:                                     # manuscript figure only
        use_paper_style()
        for ext in ("pdf", "png"):
            plot_overview(D, show, f"{out_dir}/fig_dist_main_paper.{ext}", outcome, means, targets=targets)
        print(f"[FIGURES] fig_dist_main_paper.pdf/.png -> {out_dir}", flush=True)
        return
    plot_overview(D, show, f"{out_dir}/fig_dist_main.png", outcome, means, targets=targets)
    for t in D["target"].unique():
        if all_configs:
            plot_target_grid(D, t, f"{out_dir}/fig_dist_{t}_all_configs.png", outcome)
        if singles:
            plot_single(D, t, show, f"{out_dir}/fig_dist_{t}.png", outcome, means)
    print(f"[FIGURES] fig_dist_main.png ({', '.join(targets)}; {show})"
          + (" + one figure per variable" if singles else "") + f" -> {out_dir}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--outcome", default=None)
    ap.add_argument("--show", default="L18_lam0.3", help="the steering setting to show")
    ap.add_argument("--targets", nargs="*", default=None, help=f"panels of the main figure (default {MAIN_TARGETS})")
    ap.add_argument("--singles", action="store_true", help="also save one figure per variable")
    ap.add_argument("--all_configs", action="store_true", help="also draw the layer x lambda grid per variable")
    ap.add_argument("--paper", action="store_true", help="5.5-inch manuscript version (pdf + png)")
    a = ap.parse_args()
    plot_all(os.path.expanduser(a.csv), a.out_dir, a.outcome, a.show, a.all_configs, a.targets, a.singles, a.paper)
