#!/usr/bin/env python
# =============================================================================
# 06c. CAA steering metrics at POPULATION-SHARE thresholds (top k% flagged)  [CPU]
#
# Same steered embeddings and frozen heads as 06b, but instead of a fixed
# probability tau, each setting is thresholded so that exactly the top k% of
# ALL patients (pooled out-of-fold predictions, both races) are flagged:
#     t_k(setting) = quantile(p_setting, 1 - k),   flagged = p >= t_k
# This matches the learned (TPR-gap) steering note: one population-wide
# threshold per setting, k in {5, 10, 20}%. Because the flagged share is fixed,
# a uniform shift of all risks cannot change who is flagged.
#
# Per (condition, layer, mode, alpha, k):
#   threshold, flag rate / TPR / FDR / accuracy by race and pooled,
#   cases detected (TP), TPR gap (Black - White) with 95% CI, and
#   delta TPR gap vs alpha = 0 (same condition, layer, k) with a PAIRED 95% CI
#   (same person-level resamples; threshold held at its full-sample value).
# Per (condition, layer, mode, alpha): AUROC pooled / by race, O/E by race.
#
# Steered embeddings (all models, same layout):
#   {ROOT}/result/{name}/{tag}/steering_runs/steer_{cond}_L{L}.npz (cohort order, key patient_id)
# Heads: result/{name}/{tag}/probes/models/{cond}__{head_rep}__fold{k}.joblib
# Cohort: disease_data/{name}/{name}_cohort.parquet; folds: result/{name}/folds.parquet
#   default head_rep: mean_L24 (GatorTron), last_L12 (CLMBR / MOTOR).
#   --head_rep cls_last (GatorTron) needs 06a run with --save_cls (keys "*__cls").
#
# Outputs per outcome in result/{name}/{tag}/steering/:
#   steer_topk.csv          one row per (condition, layer, mode, alpha, k)
#   steer_topk_auroc.csv    one row per (condition, layer, mode, alpha)
#   (file names get a suffix "_{head_rep}" when --head_rep is not the default)
#
# Usage:
#   python 06c_topk_metrics.py --model_tag gatortronS --n_jobs 8
#   python 06c_topk_metrics.py --model_tag clmbr-t-base --names ckd --n_jobs 8
#   python 06c_topk_metrics.py --model_tag gatortronS --head_rep cls_last   # after 06a --save_cls
# =============================================================================
import argparse
import os
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
NAMES  = ["ckd", "t2d", "cihd", "hypothyroidism"]
CONDS  = ["text_with_race", "text_no_race"]
TOPK   = [0.05, 0.10, 0.20]
BLACK  = "Black or African American"
N_FOLDS, SEED = 5, 42
FEMR_TAGS = ("clmbr", "motor", "gpt")   # gpt = hf-ehr Context Clues (head last_L12)
warnings.filterwarnings("ignore", category=RuntimeWarning)


def auc(y, p):
    return roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan


def ci(x):
    x = np.asarray(x, float)
    return tuple(np.nanpercentile(x, [2.5, 97.5])) if np.isfinite(x).any() else (np.nan, np.nan)


def rates(f, y, m):
    """f, y, m: (..., n) bool. TPR, FDR, flag rate, accuracy, TP count within mask m."""
    tp = (f & y & m).sum(-1)
    fp = (f & ~y & m).sum(-1)
    pos = (y & m).sum(-1)
    n = m.sum(-1)
    correct = ((f == y) & m).sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return tp / pos, fp / (tp + fp), (f & m).sum(-1) / n, correct / n, tp


def evaluate(key, y, b, p, p0, boot):
    """Metrics for one setting; p0 = alpha = 0 predictions of the same condition/layer."""
    cond, L, mode, a = key
    allm = np.ones_like(b)
    yb, bb = y[boot], b[boot]                        # (B, n) bool
    rows = []
    for k in TOPK:
        t, t0 = np.quantile(p, 1 - k), np.quantile(p0, 1 - k)
        f, f0 = p >= t, p0 >= t0
        r = {"condition": cond, "layer": L, "mode": mode, "alpha": a, "topk": k, "threshold": t}
        for g, m in [("black", b), ("white", ~b), ("all", allm)]:
            tpr, fdr, fl, acc, tp = rates(f, y, m)
            r.update({f"tpr_{g}": tpr, f"fdr_{g}": fdr, f"flag_rate_{g}": fl,
                      f"acc_{g}": acc, f"tp_{g}": int(tp)})
        r["tpr_gap"] = r["tpr_black"] - r["tpr_white"]
        r["fdr_gap"] = r["fdr_black"] - r["fdr_white"]
        tb0, _, _, _, _ = rates(f0, y, b)
        tw0, _, _, _, _ = rates(f0, y, ~b)
        r["d_tpr_gap"] = r["tpr_gap"] - (tb0 - tw0)

        # bootstrap: thresholds fixed at their full-sample values
        fbt, f0bt = p[boot] >= t, p0[boot] >= t0
        gb = rates(fbt, yb, bb)[0] - rates(fbt, yb, ~bb)[0]
        g0 = rates(f0bt, yb, bb)[0] - rates(f0bt, yb, ~bb)[0]
        r["tpr_gap_lo"], r["tpr_gap_hi"] = ci(gb)
        r["d_tpr_gap_lo"], r["d_tpr_gap_hi"] = ci(gb - g0)
        tbb, twb = rates(fbt, yb, bb)[0], rates(fbt, yb, ~bb)[0]
        r["tpr_black_lo"], r["tpr_black_hi"] = ci(tbb)
        r["tpr_white_lo"], r["tpr_white_hi"] = ci(twb)
        rows.append(r)
    au = {"condition": cond, "layer": L, "mode": mode, "alpha": a,
          "auroc": auc(y, p), "auroc_black": auc(y[b], p[b]), "auroc_white": auc(y[~b], p[~b]),
          "oe_black": p[b].mean() / y[b].mean(), "oe_white": p[~b].mean() / y[~b].mean(),
          "mean_p": p.mean()}
    return rows, au


def steered_arrays(name, root, tag, cond, coh, use_cls):
    """Yield (layer, setting key, X) with rows in cohort order."""
    runs = f"{root}/result/{name}/{tag}/steering_runs"
    for f in sorted(os.listdir(runs)):
        if not f.startswith(f"steer_{cond}_L"):
            continue
        L = int(f.split("_L")[-1].split(".")[0])
        z = np.load(f"{runs}/{f}")
        assert (z["patient_id"] == coh["patient_id"].to_numpy()).all(), f"{f}: rows != cohort"
        for s in z.files:
            if s == "patient_id" or s.endswith("__cls") != use_cls:
                continue
            yield L, s.replace("__cls", ""), z[s].astype(np.float32)


def run_outcome(name, root, tag, head_rep, n_jobs, n_boot, suffix):
    t0 = time.time()
    data = f"{root}/disease_data/{name}"
    base = f"{root}/result/{name}"
    mbase = f"{base}/{tag}"
    cols = ["patient_id", "race", "label"]
    coh = pd.read_parquet(f"{data}/{name}_cohort.parquet", columns=cols)
    folds = pd.read_parquet(f"{base}/folds.parquet")
    assert (folds["patient_id"].to_numpy() == coh["patient_id"].to_numpy()).all()
    folds = folds["fold"].to_numpy()
    y = coh["label"].to_numpy().astype(bool)
    b = (coh["race"] == BLACK).to_numpy()
    boot = np.random.default_rng(SEED).integers(0, len(y), size=(n_boot, len(y)), dtype=np.int32)
    oof04 = pd.read_parquet(f"{mbase}/probes/oof_predictions.parquet")
    print(f"\n========== {name} | {tag} | head {head_rep} | n={len(y):,} | cases={y.sum()} "
          f"| Black={b.sum():,} ==========", flush=True)

    jobs = []
    for cond in CONDS:
        heads = [joblib.load(f"{mbase}/probes/models/{cond}__{head_rep}__fold{k}.joblib")["outcome_probe"]
                 for k in range(N_FOLDS)]
        ref = oof04[(oof04.condition == cond) & (oof04.rep == head_rep)]["p_ckd"].to_numpy()
        preds = {}
        for L, s, X in steered_arrays(name, root, tag, cond, coh, head_rep == "cls_last"):
            p = np.empty(len(y))
            for k in range(N_FOLDS):
                te = folds == k
                p[te] = heads[k].predict_proba(X[te])[:, 1]
            mode, a = s.split("_a")[0], float(s.split("_a")[1])
            preds[(cond, L, mode, a)] = p
            if mode == "signed" and a == 0:
                print(f"[CHECK] {cond} L{L} alpha=0 vs 04 {head_rep}: max |dp| = "
                      f"{np.abs(p - ref).max():.2e}", flush=True)
        if not preds:
            raise SystemExit(f"no steered arrays for {cond} (head {head_rep}); "
                             "for cls_last run 06a with --save_cls first")
        for key, p in preds.items():
            jobs.append((key, p, preds[(cond, key[1], "signed", 0.0)]))

    res = Parallel(n_jobs=n_jobs)(delayed(evaluate)(key, y, b, p, p0, boot) for key, p, p0 in jobs)
    topk = pd.DataFrame([r for rows, _ in res for r in rows]).sort_values(
        ["condition", "layer", "mode", "alpha", "topk"])
    au = pd.DataFrame([a for _, a in res]).sort_values(["condition", "layer", "mode", "alpha"])
    for t in (topk, au):
        t.insert(0, "outcome", name)
        t.insert(1, "model", tag)
        t.insert(2, "head_rep", head_rep)
    out = f"{mbase}/steering"
    os.makedirs(out, exist_ok=True)
    topk.to_csv(f"{out}/steer_topk{suffix}.csv", index=False)
    au.to_csv(f"{out}/steer_topk_auroc{suffix}.csv", index=False)

    r3 = lambda d: d.round(3).to_string(index=False)
    Lmax = int(topk.layer.max())
    s = topk[(topk.condition == "text_with_race") & (topk["mode"] == "signed") & (topk.layer == Lmax)
             & topk.alpha.isin([-2.0, -1.0, 0.0]) & (topk.topk == 0.10)]
    print(f"[L{Lmax} signed | with race | top 10%] TPR by race, gap, cases detected")
    print(r3(s[["alpha", "tpr_black", "tpr_white", "tpr_gap", "tpr_gap_lo", "tpr_gap_hi",
                "d_tpr_gap", "d_tpr_gap_lo", "d_tpr_gap_hi", "flag_rate_black", "flag_rate_white",
                "tp_all", "acc_all"]]))
    nr = topk[(topk.condition == "text_no_race") & (topk["mode"] == "signed") & (topk.alpha == 0)
              & (topk.layer == Lmax)]
    print("[no race, no steering] top k: gap, cases detected")
    print(r3(nr[["topk", "tpr_black", "tpr_white", "tpr_gap", "tp_all"]]))
    print(f"Saved {out}/steer_topk{suffix}.csv, steer_topk_auroc{suffix}.csv | "
          f"{(time.time() - t0) / 60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--names", nargs="+", default=NAMES)
    ap.add_argument("--model_tag", default="gatortronS")
    ap.add_argument("--head_rep", default=None,
                    help="default: last_L12 for clmbr/motor, mean_L24 for GatorTron; or cls_last")
    ap.add_argument("--n_jobs", type=int, default=8)
    ap.add_argument("--n_boot", type=int, default=500)
    args = ap.parse_args()
    default = "last_L12" if args.model_tag.startswith(FEMR_TAGS) else "mean_L24"
    head = args.head_rep or default
    suffix = "" if head == default else f"_{head}"
    pd.set_option("display.width", 250, "display.max_columns", 40)
    for n in args.names:
        run_outcome(n, args.root, args.model_tag, head, args.n_jobs, args.n_boot, suffix)


if __name__ == "__main__":
    main()
