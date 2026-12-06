#!/usr/bin/env python
# =============================================================================
# steering_probe.py  What do frozen probes read from the representation, with vs without
#                    steering?  (replaces 02_probe_sdoh.py)  [CPU]
#
#   Probes (all FROZEN, all from 04, fold k applied to fold k = out-of-fold), on the readout rep
#   that the outcome head uses (--head_rep: GatorTron cls_last, femr / hf-ehr last_L12):
#     outcome     04 outcome head (text_with_race__{rep}__fold{k}.joblib)      -> predicted risk
#     race        04 race probe trained WITH the race word (same joblib)        -> P(Black)
#     race_proxy  04 race probe trained WITHOUT the race word
#                 (text_no_race__{rep}__fold{k}.joblib)                          -> P(Black) from proxies
#     SDOH x 10   04 --sdoh probes (text_with_race__{rep}__fold{k}__sdoh.joblib): education, adi,
#                 5 x svi, current_smoker, alcohol_use, food_insecure (+ multinomial education)
#   All probes were trained on the UNSTEERED 03 embedding, so CAA and learned steering are read by
#   the same probes. Ruofan's probe_sdoh.py refit the SDOH probes in-run on its own "none"
#   embedding with the same estimators; the 04 probes differ from those only by fp16 noise.
#
#   Conditions
#     --method caa      none = 03 text_with_race [rep], race_removed = 03 text_no_race [rep],
#                       L{L}_{mode}_a{alpha:+g} = 06a steering_runs/steer_text_with_race_L{L}.npz
#                       (key + "__cls" when rep = cls_last); --modes, --layers
#     --method learned  cls_{condition}.npz (patient_id, cls) in --emb_dir (default
#                       result/{name}/{tag}/learned_steering_emb, from 07c): none / race_removed / L{l}_lam{x}
#
#   Per (target, condition): mean prediction by race, Black - White gap, smd (gap in SD of the
#   "none" predictions) with person-level bootstrap CI, shift of each group vs none, Wasserstein /
#   KS distance, and how well the probe still reads its target (perf: AUROC for outcome / race /
#   binary SDOH, R2 for continuous SDOH; overall and within each race).
#
# Outputs (aggregated only), result/{name}/{tag}/steering_probes/{method}_{head_rep}/ (--out_subdir):
#   targets_by_race.csv, steering_probe_summary.csv, steering_probe_distributions.csv,
#   fig_probe_gap.png, dist_figures/ (plot_sdoh_dists.py, if matplotlib is available)
#
# Needs: 04 run with SDOH probes for this model (04_cv_probes.py --sdoh_only), the SDOH targets
#        (preprocess/02g), and for caa 06a (--save_cls for GatorTron), for learned 07c.
#
# Usage (CPU):
#   python steering_probe.py --model_tag gatortronS --names ckd --method caa
#   python steering_probe.py --model_tag gatortronS --names ckd t2d cihd hypothyroidism --method learned
# =============================================================================
import argparse
import glob
import os
import re
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.metrics import r2_score, roc_auc_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
HERE  = os.path.dirname(os.path.abspath(__file__))
BLACK = "Black or African American"
N_FOLDS, SEED = 5, 42
FEMR_TAGS = ("clmbr", "motor", "gpt")
PROBE_TARGETS = [  # (name, kind, label)
    ("outcome", "bin", "Outcome head: predicted risk"),
    ("race", "bin", "Race probe: P(Black)"),
    ("race_proxy", "bin", "Race probe without race word: P(Black)"),
]
SDOH_TARGETS = [
    ("education", "cont", "Education (0 = <HS … 4 = graduate)"),
    ("adi", "cont", "ADI national percentile"),
    ("svi_ses", "cont", "SVI 1: socioeconomic status"),
    ("svi_household", "cont", "SVI 2: household characteristics"),
    ("svi_minority", "cont", "SVI 3: racial & ethnic minority status"),
    ("svi_housing", "cont", "SVI 4: housing type & transportation"),
    ("svi_overall", "cont", "SVI overall"),
    ("current_smoker", "bin", "Current smoker (prob.)"),
    ("alcohol_use", "bin", "Alcohol use (prob.)"),
    ("food_insecure", "bin", "Food insecurity (prob.)"),
]
TARGETS = PROBE_TARGETS + SDOH_TARGETS
MAIN_PANELS = ["race", "race_proxy", "outcome", "education", "adi", "food_insecure"]
C_BLACK, C_WHITE, INK, INK2, GRID, AXIS = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
EDU_LABELS = ["<HS", "HS/GED", "Some college/assoc.", "Bachelor's", "Graduate/prof."]
MIN_CELL = 11                      # suppress observed cells with 1-10 persons
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*did not converge.*")


# -----------------------------------------------------------------------------
# metrics / distributions (from probe_sdoh.py; education falls back to "cont" without a multinomial probe)
# -----------------------------------------------------------------------------
def dist_table(T, preds, cat, is_b):
    """Aggregated predicted distributions by race and condition (+ observed), for plot_sdoh_dists.py.
    continuous -> histogram density on bins shared by all conditions; education -> mean class
    probability per category; binary -> mean predicted probability of No / Yes.
    Observed cells with 1-10 persons are suppressed (NaN)."""
    rows, groups = [], [("Black", is_b), ("White", ~is_b)]
    for t, kind, _ in TARGETS:
        dk = "cat" if (t == "education" and cat is not None) else ("bin" if kind == "bin" else "cont")
        y = T[t].to_numpy(dtype=float)
        if dk == "cont":
            # range covers 99.9% of EVERY race x condition group, so no group's tail is cut off
            q = [np.nanpercentile(preds[c][t][m], [0.05, 99.95]) for c in preds for _, m in groups]
            lo, hi = min(a for a, _ in q), max(b for _, b in q)
            edges = np.linspace(lo, hi, 51)
            for c in preds:
                for g, m in groups:
                    h, _ = np.histogram(preds[c][t][m], bins=edges, density=True)
                    rows += [{"target": t, "kind": dk, "condition": c, "group": g, "x_left": edges[i],
                              "x_right": edges[i + 1], "value": h[i]} for i in range(len(h))]
            oe = np.linspace(np.nanmin(y), np.nanmax(y), 26)
            for g, m in groups:
                cnt, _ = np.histogram(y[m & ~np.isnan(y)], bins=oe)
                dens = np.where((cnt > 0) & (cnt < MIN_CELL), np.nan, cnt / max(cnt.sum(), 1) / np.diff(oe))
                rows += [{"target": t, "kind": dk, "condition": "observed", "group": g, "x_left": oe[i],
                          "x_right": oe[i + 1], "value": dens[i]} for i in range(len(cnt))]
        else:
            labels = EDU_LABELS if dk == "cat" else ["No", "Yes"]
            for c in preds:
                P = cat[c] if dk == "cat" else np.column_stack([1 - preds[c][t], preds[c][t]])
                for g, m in groups:
                    share = np.nanmean(P[m], axis=0)
                    rows += [{"target": t, "kind": dk, "condition": c, "group": g, "category": k,
                              "category_label": labels[k], "value": share[k]} for k in range(len(labels))]
            for g, m in groups:
                cnt = np.bincount(y[m & ~np.isnan(y)].astype(int), minlength=len(labels))
                share = np.where((cnt > 0) & (cnt < MIN_CELL), np.nan, cnt / max(cnt.sum(), 1))
                rows += [{"target": t, "kind": dk, "condition": "observed", "group": g, "category": k,
                          "category_label": labels[k], "value": share[k]} for k in range(len(labels))]
    return pd.DataFrame(rows)


def perf(y, p, kind):
    ok = ~np.isnan(y)
    if ok.sum() < 20:
        return np.nan
    if kind == "cont":
        return r2_score(y[ok], p[ok])
    return roc_auc_score(y[ok], p[ok]) if 0 < y[ok].sum() < ok.sum() else np.nan


def fig_gap(S, path, title, steered):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": AXIS, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.labelcolor": INK2})
    conds = [c for c in ["none"] + steered + ["race_removed"] if c in set(S["condition"])]
    names = {"none": "No steering", "race_removed": "Race word removed"}
    colors = {"none": INK2, "race_removed": C_WHITE}
    for i, c in enumerate(steered):
        colors[c] = RAMP[min(i + 1, len(RAMP) - 1)]
    fig, ax = plt.subplots(figsize=(7.2, 0.5 * len(TARGETS) + 1.4))
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.axvline(0, color=AXIS, lw=0.9)
    for r, (t, _, lab) in enumerate(TARGETS):
        for k, c in enumerate(conds):
            row = S[(S["target"] == t) & (S["condition"] == c)]
            if row.empty:
                continue
            yv = r + (k - (len(conds) - 1) / 2) * 0.14
            ax.plot([row["smd_lo"].iloc[0], row["smd_hi"].iloc[0]], [yv, yv], color=colors[c], lw=1.1, alpha=0.6)
            ax.plot(row["smd"].iloc[0], yv, "o", color=colors[c], ms=5, mec="white", mew=1)
    ax.set_yticks(range(len(TARGETS)))
    ax.set_yticklabels([lab for _, _, lab in TARGETS], fontsize=8)
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Black − White gap in predicted value (SD of unsteered predictions; 95% bootstrap CI)")
    handles = [Line2D([], [], marker="o", lw=0, color=colors[c], label=names.get(c, f"Steered {c}")) for c in conds]
    H = fig.get_figheight()
    fig.text(0.01, 1 - 0.1 / H, f"{title}: race gap read by frozen probes, before vs after steering",
             ha="left", va="top", fontsize=11.5, fontweight="bold", color=INK)
    fig.legend(handles=handles, loc="upper left", ncol=3, bbox_to_anchor=(0.005, 1 - 0.38 / H), frameon=False,
               fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.85 / H))
    fig.savefig(path, dpi=180)
    plt.close(fig)


# -----------------------------------------------------------------------------
# conditions and frozen probes
# -----------------------------------------------------------------------------
def load_conditions(args, base, tag, pid):
    E = {}
    if args.method == "caa":
        sfx = "__cls" if args.head_rep == "cls_last" else ""
        for cond, lab in [("text_with_race", "none"), ("text_no_race", "race_removed")]:
            d = np.load(f"{base}/embeddings/{tag}_{cond}.npz")
            assert (d["patient_id"] == pid).all(), f"03 {cond}: rows != cohort"
            E[lab] = d[args.head_rep].astype(np.float32)
        for f in sorted(glob.glob(f"{base}/steering_runs/steer_text_with_race_L*.npz")):
            L = int(f.split("_L")[-1].split(".")[0])
            if args.layers and L not in args.layers:
                continue
            z = np.load(f)
            assert (z["patient_id"] == pid).all(), f"{f}: rows != cohort"
            keys = [k for k in z.files if k != "patient_id" and k.endswith("__cls") == (sfx == "__cls")]
            if not keys:
                raise SystemExit(f"{f}: no keys for head_rep {args.head_rep} (cls_last needs 06a --save_cls)")
            for k in keys:
                s = k[:-len(sfx)] if sfx else k
                if s.split("_a")[0] in args.modes:
                    E[f"L{L}_{s}"] = z[k].astype(np.float32)
    else:
        d = args.emb_dir or f"{base}/learned_steering_emb"
        for f in sorted(glob.glob(f"{d}/cls_*.npz")):
            z = np.load(f)
            assert (z["patient_id"] == pid).all(), f"{f}: rows != cohort"
            key = "cls" if "cls" in z.files else [k for k in z.files if k != "patient_id"][0]
            E[os.path.basename(f)[4:-4]] = z[key].astype(np.float32)
        if "none" not in E:
            raise SystemExit(f"no cls_none.npz in {d}")
    return E


def load_probes(base, rep, k):
    """Fold-k frozen probes from 04: {target: Z -> prediction}, multinomial education or None."""
    md = f"{base}/probes/models"
    a = joblib.load(f"{md}/text_with_race__{rep}__fold{k}.joblib")
    b = joblib.load(f"{md}/text_no_race__{rep}__fold{k}.joblib")
    sp = f"{md}/text_with_race__{rep}__fold{k}__sdoh.joblib"
    if not os.path.exists(sp):
        raise SystemExit(f"{sp} not found: run 04_cv_probes.py --sdoh_only for this model first")
    s = joblib.load(sp)["sdoh_probes"]
    f = {"outcome": lambda Z, m=a["outcome_probe"]: m.predict_proba(Z)[:, 1],
         "race": lambda Z, m=a["race_probe"]: m.predict_proba(Z)[:, 1],
         "race_proxy": lambda Z, m=b["race_probe"]: m.predict_proba(Z)[:, 1]}
    for t, kind, _ in SDOH_TARGETS:
        m = s[t]
        f[t] = (lambda Z, m=m: m.predict(Z)) if kind == "cont" else (lambda Z, m=m: m.predict_proba(Z)[:, 1])
    return f, s.get("education_cat")


# -----------------------------------------------------------------------------
# one outcome
# -----------------------------------------------------------------------------
def run_outcome(name, args):
    tag = args.model_tag
    base = f"{args.root}/result/{name}/{tag}"
    out = f"{base}/steering_probes/{args.out_subdir or f'{args.method}_{args.head_rep}'}"
    if os.path.exists(f"{out}/SOURCE.txt"):
        raise SystemExit(f"[STOP] {out} holds imported results (SOURCE.txt); pass another --out_subdir")
    os.makedirs(out, exist_ok=True)
    print(f"\n==================== {name} | {tag} | {args.method} | {args.head_rep} -> {out} ====================",
          flush=True)

    coh = pd.read_parquet(f"{args.root}/disease_data/{name}/{name}_cohort.parquet",
                          columns=["patient_id", "person_id", "race", "label"])
    pid = coh["patient_id"].to_numpy()
    is_b = (coh["race"] == BLACK).to_numpy()
    folds = pd.read_parquet(f"{args.root}/result/{name}/folds.parquet").set_index("patient_id").loc[pid, "fold"].to_numpy()

    T = pd.read_parquet(args.targets)
    T = T.assign(person_id=T["person_id"].astype(str)).set_index("person_id")
    T = T.reindex(coh["person_id"].astype(str).to_numpy()).reset_index(drop=True)
    T["outcome"] = coh["label"].to_numpy(dtype=float)
    T["race"] = is_b.astype(float)
    T["race_proxy"] = is_b.astype(float)
    cov = []
    for t, kind, _ in TARGETS:
        y = T[t].to_numpy(dtype=float)
        for g, m in [("Black", is_b), ("White", ~is_b)]:
            ok = m & ~np.isnan(y)
            cov.append({"target": t, "group": g, "n_known": int(ok.sum()), "n_group": int(m.sum()),
                        "true_mean": float(np.mean(y[ok])) if ok.any() else np.nan})
    cov = pd.DataFrame(cov)
    cov.to_csv(f"{out}/targets_by_race.csv", index=False)

    E = load_conditions(args, base, tag, pid)
    print(f"[EMBEDDINGS] {len(E)} conditions: {list(E)}", flush=True)

    preds = {c: {t: np.full(len(pid), np.nan) for t, _, _ in TARGETS} for c in E}
    cat = None
    for k in range(N_FOLDS):
        f, catm = load_probes(base, args.head_rep, k)
        te = folds == k
        if catm is not None and cat is None:
            cat = {c: np.full((len(pid), len(EDU_LABELS)), np.nan) for c in E}
        for c in E:
            Z = E[c][te]
            for t, _, _ in TARGETS:
                preds[c][t][te] = f[t](Z)
            if catm is not None:
                P = np.zeros((int(te.sum()), len(EDU_LABELS)))
                P[:, catm[-1].classes_.astype(int)] = catm.predict_proba(Z)
                cat[c][te] = P
    print(f"[PROBES] frozen 04 probes ({args.head_rep}) applied out-of-fold | multinomial education: "
          f"{cat is not None}", flush=True)

    # CAA: alpha = 0 must reproduce the unsteered predictions
    for c in [c for c in E if re.match(r"L\d+_signed_a\+0$", c)]:
        d = max(np.abs(preds[c][t] - preds["none"][t]).max() / (np.std(preds["none"][t]) + 1e-12) for t, _, _ in TARGETS)
        print(f"[CHECK] {c} vs none: max |dpred| / SD(none) over targets = {d:.1e}", flush=True)

    rng = np.random.default_rng(SEED)
    boot = [rng.integers(0, len(pid), len(pid)) for _ in range(args.n_boot)]
    rows = []
    for t, kind, _ in TARGETS:
        y = T[t].to_numpy(dtype=float)
        sd0 = np.std(preds["none"][t])
        mb0, mw0 = preds["none"][t][is_b].mean(), preds["none"][t][~is_b].mean()
        for c in E:
            p = preds[c][t]
            mb, mw = p[is_b].mean(), p[~is_b].mean()
            bs = [(p[i][is_b[i]].mean() - p[i][~is_b[i]].mean()) / sd0 for i in boot]
            yb, yw = np.where(is_b, y, np.nan), np.where(~is_b, y, np.nan)
            rows.append({"target": t, "condition": c, "mean_black": mb, "mean_white": mw,
                         "gap_b_minus_w": mb - mw, "smd": (mb - mw) / sd0,
                         "smd_lo": np.percentile(bs, 2.5), "smd_hi": np.percentile(bs, 97.5),
                         "shift_black": mb - mb0, "shift_white": mw - mw0,
                         "wasserstein_bw": wasserstein_distance(p[is_b], p[~is_b]),
                         "ks_bw": ks_2samp(p[is_b], p[~is_b]).statistic,
                         "probe_perf": perf(y, p, kind), "perf_black": perf(yb, p, kind),
                         "perf_white": perf(yw, p, kind), "metric": "R2" if kind == "cont" else "AUROC"})
    S = pd.DataFrame(rows)
    S.insert(0, "outcome", name)
    S.insert(1, "model", tag)
    S.insert(2, "method", args.method)
    S.insert(3, "head_rep", args.head_rep)
    S.to_csv(f"{out}/steering_probe_summary.csv", index=False)

    show = args.show or ("L18_lam0.3" if args.method == "learned" else f"L18_signed_a{args.alpha_show:+g}")
    if show not in E:
        alt = sorted(c for c in E if c not in ("none", "race_removed"))
        print(f"[WARN] --show {show} not among the conditions; using {alt[-1] if alt else 'none'}")
        show = alt[-1] if alt else "none"
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(f"\n[SHIFT] Black - White gap read by frozen probes (smd = in SD of unsteered predictions) | shown: {show}")
    print(S[S["condition"].isin(["none", show, "race_removed"])][
        ["target", "condition", "mean_black", "mean_white", "smd", "smd_lo", "smd_hi", "shift_black",
         "shift_white", "probe_perf", "metric"]].round(3).to_string(index=False))

    D = dist_table(T, preds, cat, is_b)
    D.to_csv(f"{out}/steering_probe_distributions.csv", index=False)
    title = f"{name.upper()} | {tag} | {args.method}"
    layers = sorted({int(re.match(r"L(\d+)_", c).group(1)) for c in E if re.match(r"L\d+_", c)})
    steered = ([f"L{L}_lam{args.lam_show}" for L in layers] if args.method == "learned"
               else [f"L{L}_signed_a{args.alpha_show:+g}" for L in layers])
    try:
        fig_gap(S, f"{out}/fig_probe_gap.png", title, steered)
        sys.path.insert(0, HERE)
        import plot_sdoh_dists as psd
        psd.plot_all(f"{out}/steering_probe_distributions.csv", f"{out}/dist_figures", title, show=show,
                     targets=MAIN_PANELS)
    except ImportError as e:
        print(f"[FIGURES skipped] {e}: re-draw later with plot_sdoh_dists.py --csv {out}/steering_probe_distributions.csv")
    print(f"\nSaved to {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--names", nargs="+", default=["ckd"])
    ap.add_argument("--model_tag", default="gatortronS")
    ap.add_argument("--method", choices=["caa", "learned"], default="caa")
    ap.add_argument("--head_rep", default=None,
                    help="readout rep = the outcome head's (default: last_L12 for clmbr/motor/gpt, else cls_last)")
    ap.add_argument("--targets", default=None, help="default: {root}/disease_data/sdoh_targets.parquet (preprocess/02g)")
    ap.add_argument("--layers", type=int, nargs="*", default=None, help="caa: steering layers to use (default all)")
    ap.add_argument("--modes", nargs="+", default=["signed", "uniform", "random"], help="caa: 06a modes to use")
    ap.add_argument("--emb_dir", default=None,
                    help="learned: folder of cls_*.npz (default result/{name}/{tag}/learned_steering_emb)")
    ap.add_argument("--out_subdir", default=None, help="default: {method}_{head_rep}")
    ap.add_argument("--show", default=None, help="condition in the distribution figures (default L18_lam0.3 / L18_signed_a-2)")
    ap.add_argument("--alpha_show", type=float, default=-2.0, help="caa: alpha shown (all layers) in fig_probe_gap")
    ap.add_argument("--lam_show", default="0.3", help="learned: lambda shown (all layers) in fig_probe_gap")
    ap.add_argument("--n_boot", type=int, default=200)
    args = ap.parse_args()
    args.head_rep = args.head_rep or ("last_L12" if args.model_tag.startswith(FEMR_TAGS) else "cls_last")
    args.targets = args.targets or f"{args.root}/disease_data/sdoh_targets.parquet"
    for n in args.names:
        run_outcome(n, args)


if __name__ == "__main__":
    main()
