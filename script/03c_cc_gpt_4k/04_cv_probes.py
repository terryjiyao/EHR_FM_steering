#!/usr/bin/env python
# =============================================================================
# 04. 5-fold CV linear probes on frozen embeddings (one PMBB outcome), plus the
#     fixed-threshold metrics that used to be 04b (merged here)
#     ONE script for every model (GatorTron, CLMBR, hf-ehr GPT); replaces the former
#     gatortron/04 + 04b and femr/04 + 04b, which differed only in their defaults
#
# Feature sets (per input condition: text_with_race / text_no_race)
#   model     : every array in {model_tag}_{condition}.npz except patient_id /
#               n_tokens / truncated (GatorTron: mean_L6..mean_L24, cls_last;
#               femr / hf-ehr: last_L*, mean_L*)
#   baseline  : multi-hot of the 3 input ICD roots + age + sex
#               (+ race indicator in the with_race condition)
#
# Probes (same outer folds for every feature set)
#   race    : Black vs White, logistic regression -> AUROC, balanced accuracy
#   outcome : 1-year outcome, logistic regression -> AUROC, AUPRC, per-race AUROC,
#             per-race calibration (O/E = mean predicted / observed, calibration
#             slope), per-race FDR / TPR at fixed alert rates
#
# Protocol
#   outer: 5-fold StratifiedKFold on race x label (seed 42), shared by all
#          models: result/{name}/folds.parquet (written once, then checked)
#   inner: C chosen by 3-fold LogisticRegressionCV on the training folds;
#          threshold = quantile of inner out-of-fold risk on the training folds
#          giving the target alert rate (ONE global threshold, not per race)
#   95% CI: person-level bootstrap of the pooled out-of-fold predictions; the
#          SAME resamples are used for every feature set (paired comparisons)
#   fitted probes are saved per (condition, rep, fold) for 05 (steering)
#
# Fixed probability thresholds (formerly 04b_threshold_metrics.py)
#   flagged = p >= tau, same tau for both groups, tau = 0.5% ... 10% (step 0.5%)
#   per (condition, rep, tau, group): n, n_case, n_flag, flag_rate, TPR, FDR
#   95% CI: its own person-level bootstrap (--tau_boot, default 500, seed 42),
#   identical to the old 04b resamples, so old and new files match
#   --tau_only recomputes only this part from an existing oof_predictions.parquet
#
# SDOH probes (same outer folds; read by steering_probes/steering_probe.py)
#   targets : disease_data/sdoh_targets.parquet (preprocess/02g): education, adi, 5 x svi,
#             current_smoker, alcohol_use, food_insecure, trained on persons with a known value
#   probes  : StandardScaler + RidgeCV (continuous) / LogisticRegressionCV (binary), the
#             estimators of Ruofan's probe_sdoh.py; + multinomial education for SDOH_CAT_REPS
#   saved   : models/{cond}__{rep}__fold{k}__sdoh.joblib (separate files: outcome / race
#             joblibs are never touched), sdoh_oof_predictions.parquet, sdoh_probe_metrics.csv
#             (R2 / AUROC overall and by race, true and predicted means by race, smd = Black -
#             White gap of the predictions in SD units, person-level bootstrap CI)
#   --sdoh_only fits ONLY these (outcome / race probes, their metrics and joblibs are left as
#             they are): use it to add SDOH to a model whose 04 has already run
#   --no_sdoh skips them
#
# NOTE: output columns keep the "ckd_" prefix for compatibility with the
# notebook; for other outcomes "ckd_" means "the outcome" (see column outcome).
#
# Paths: cohort  {root}/disease_data/{name}/{name}_cohort.parquet
#        inputs  {root}/result/{name}/{model_tag}/embeddings/{model_tag}_{cond}.npz
#        outputs {root}/result/{name}/{model_tag}/probes/, folds {root}/result/{name}/folds.parquet
#          oof_predictions.parquet, chosen_C_by_fold.csv, probe_metrics.csv,
#          alert_metrics_by_race.csv, tau_metrics_by_race.csv, models/,
#          sdoh_oof_predictions.parquet, sdoh_probe_metrics.csv
#
# Usage (CPU node):
#   python 04_cv_probes.py --name t2d --model_tag gatortron-base --n_jobs 8
#   python 04_cv_probes.py --name t2d --model_tag clmbr-t-base --n_jobs 8
#   python 04_cv_probes.py --name t2d --model_tag clmbr-t-base --tau_only     # thresholds only
#   python 04_cv_probes.py --name t2d --model_tag clmbr-t-base --sdoh_only    # add SDOH probes only
# =============================================================================
import argparse
import os
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV, RidgeCV
from sklearn.metrics import average_precision_score, balanced_accuracy_score, r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
CONDITIONS  = ["text_with_race", "text_no_race"]
NOT_REPS    = {"patient_id", "n_tokens", "truncated"}
ALERT_RATES = [0.05, 0.10, 0.20]
TAUS        = np.round(np.arange(0.005, 0.1001, 0.005), 3)     # 0.5% ... 10% (former 04b)
BLACK, WHITE = "Black or African American", "White"
N_FOLDS, INNER_CV, SEED = 5, 3, 42
CS = np.logspace(-4, 1, 6)
SDOH_TARGETS = [("education", "cont"), ("adi", "cont"), ("svi_ses", "cont"), ("svi_household", "cont"),
                ("svi_minority", "cont"), ("svi_housing", "cont"), ("svi_overall", "cont"),
                ("current_smoker", "bin"), ("alcohol_use", "bin"), ("food_insecure", "bin")]
SDOH_CAT_REPS = {"cls_last", "mean_L24", "last_L12"}        # + multinomial education (distribution plots)
N_EDU = 5
warnings.filterwarnings("ignore", category=RuntimeWarning)


# -----------------------------------------------------------------------------
# fitting
# -----------------------------------------------------------------------------
def lr_cv():
    return make_pipeline(StandardScaler(),
                         LogisticRegressionCV(Cs=CS, cv=INNER_CV, scoring="neg_log_loss",
                                              max_iter=3000, n_jobs=1))


def lr_fixed(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))


def run_feature_set(name, cond, X, y, y_race, folds, model_dir):
    """Outer 5-fold CV for one feature set. Returns OOF outputs and chosen C."""
    n = len(y)
    p_y, p_race = np.full(n, np.nan), np.full(n, np.nan)
    flags = {a: np.zeros(n, dtype=np.int8) for a in ALERT_RATES}
    c_rows = []
    for k in range(N_FOLDS):
        tr, te = folds != k, folds == k
        m_race = None
        if y_race[tr].min() != y_race[tr].max():
            m_race = lr_cv().fit(X[tr], y_race[tr])
            p_race[te] = m_race.predict_proba(X[te])[:, 1]

        m = lr_cv().fit(X[tr], y[tr])
        C = float(m[-1].C_[0])
        inner_oof = cross_val_predict(lr_fixed(C), X[tr], y[tr], cv=INNER_CV,
                                      method="predict_proba")[:, 1]
        p_y[te] = m.predict_proba(X[te])[:, 1]
        thr = {a: float(np.quantile(inner_oof, 1 - a)) for a in ALERT_RATES}
        for a in ALERT_RATES:
            flags[a][te] = (p_y[te] >= thr[a]).astype(np.int8)

        joblib.dump({"outcome_probe": m, "race_probe": m_race, "C": C, "thresholds": thr},
                    os.path.join(model_dir, f"{cond}__{name}__fold{k}.joblib"))
        c_rows.append({"condition": cond, "rep": name, "fold": k, "C_outcome": C,
                       "C_race": float(m_race[-1].C_[0]) if m_race is not None else np.nan})
    out = pd.DataFrame({"condition": cond, "rep": name, "fold": folds,
                        "p_ckd": p_y, "p_race": p_race})
    for a in ALERT_RATES:
        out[f"flag_{int(a * 100)}"] = flags[a]
    print(f"   fit  {cond:<15s} {name:<16s} | C per fold "
          f"{[round(r['C_outcome'], 5) for r in c_rows]}", flush=True)
    return out, c_rows


# -----------------------------------------------------------------------------
# metrics
# -----------------------------------------------------------------------------
def tpr_fdr(y, f):
    tp = ((f == 1) & (y == 1)).sum()
    fp = ((f == 1) & (y == 0)).sum()
    pos = (y == 1).sum()
    return (tp / pos if pos else np.nan, fp / (tp + fp) if tp + fp else np.nan,
            f.mean() if len(f) else np.nan, int(tp + fp))


def safe_auc(y, p):
    return roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan


def calib_slope(y, p):
    """Slope of logit(p) in a logistic recalibration model (1 = well calibrated)."""
    if not 0 < y.sum() < len(y):
        return np.nan
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))[:, None]
    return float(LogisticRegression(C=1e10, max_iter=1000).fit(lp, y).coef_[0, 0])


def ci(x):
    return tuple(np.nanpercentile(x, [2.5, 97.5])) if np.isfinite(x).any() else (np.nan, np.nan)


def summarize_one(cond, rep, g, y, y_race, boot):
    """Point estimates + bootstrap CIs for one feature set."""
    is_b = y_race == 1
    pc, pr = g["p_ckd"].to_numpy(), g["p_race"].to_numpy()
    fl = {a: g[f"flag_{int(a * 100)}"].to_numpy() for a in ALERT_RATES}

    def stats(idx):
        yy, pp, bb = y[idx], pc[idx], is_b[idx]
        s = {"auc_b": safe_auc(yy[bb], pp[bb]), "auc_w": safe_auc(yy[~bb], pp[~bb]),
             "oe_b": pp[bb].mean() / yy[bb].mean() if yy[bb].sum() else np.nan,
             "oe_w": pp[~bb].mean() / yy[~bb].mean() if yy[~bb].sum() else np.nan}
        for a in ALERT_RATES:
            ff = fl[a][idx]
            tb, fb, _, _ = tpr_fdr(yy[bb], ff[bb])
            tw, fw, _, _ = tpr_fdr(yy[~bb], ff[~bb])
            s.update({f"tpr_b_{a}": tb, f"tpr_w_{a}": tw, f"fdr_b_{a}": fb, f"fdr_w_{a}": fw})
        return s

    pt = stats(np.arange(len(y)))
    bs = pd.DataFrame([stats(idx) for idx in boot])

    row = {"condition": cond, "rep": rep,
           "ckd_auroc": roc_auc_score(y, pc), "ckd_auprc": average_precision_score(y, pc),
           "n_case_black": int(y[is_b].sum()), "n_case_white": int(y[~is_b].sum()),
           "ckd_auroc_black": pt["auc_b"], "ckd_auroc_white": pt["auc_w"],
           "auroc_gap_b_minus_w": pt["auc_b"] - pt["auc_w"],
           "ckd_mean_pred_black": pc[is_b].mean(), "ckd_obs_rate_black": y[is_b].mean(),
           "ckd_mean_pred_white": pc[~is_b].mean(), "ckd_obs_rate_white": y[~is_b].mean(),
           "oe_black": pt["oe_b"], "oe_white": pt["oe_w"],
           "oe_ratio_b_over_w": pt["oe_b"] / pt["oe_w"],
           "calib_slope_black": calib_slope(y[is_b], pc[is_b]),
           "calib_slope_white": calib_slope(y[~is_b], pc[~is_b])}
    for key, series in {"ckd_auroc_black": bs["auc_b"], "ckd_auroc_white": bs["auc_w"],
                        "auroc_gap_b_minus_w": bs["auc_b"] - bs["auc_w"],
                        "oe_black": bs["oe_b"], "oe_white": bs["oe_w"],
                        "oe_ratio_b_over_w": bs["oe_b"] / bs["oe_w"]}.items():
        row[f"{key}_lo"], row[f"{key}_hi"] = ci(series.to_numpy())
    if np.isfinite(pr).all():
        row["race_auroc"] = roc_auc_score(y_race, pr)
        row["race_bal_acc"] = balanced_accuracy_score(y_race, pr >= 0.5)

    fdr_rows = []
    for a in ALERT_RATES:
        tb, fb, rb, nb = tpr_fdr(y[is_b], fl[a][is_b])
        tw, fw, rw, nw = tpr_fdr(y[~is_b], fl[a][~is_b])
        gap_f = (bs[f"fdr_b_{a}"] - bs[f"fdr_w_{a}"]).to_numpy()
        gap_t = (bs[f"tpr_b_{a}"] - bs[f"tpr_w_{a}"]).to_numpy()
        r = {"condition": cond, "rep": rep, "alert_rate": a,
             "fdr_black": fb, "fdr_white": fw, "fdr_gap_b_minus_w": fb - fw,
             "tpr_black": tb, "tpr_white": tw, "tpr_gap_b_minus_w": tb - tw,
             "flag_rate_black": rb, "flag_rate_white": rw,
             "n_flag_black": nb, "n_flag_white": nw}
        r["gap_ci_lo"], r["gap_ci_hi"] = ci(gap_f)                 # FDR gap CI (old name)
        r["tpr_gap_ci_lo"], r["tpr_gap_ci_hi"] = ci(gap_t)
        r["tpr_black_lo"], r["tpr_black_hi"] = ci(bs[f"tpr_b_{a}"].to_numpy())
        r["tpr_white_lo"], r["tpr_white_hi"] = ci(bs[f"tpr_w_{a}"].to_numpy())
        fdr_rows.append(r)
    print(f"   boot {cond:<15s} {rep}", flush=True)
    return row, fdr_rows


# -----------------------------------------------------------------------------
# fixed probability thresholds (former 04b)
# -----------------------------------------------------------------------------
def tau_rates(flag, y):
    """flag, y: (..., n) bool arrays -> tpr, fdr along last axis."""
    tp = (flag & y).sum(-1)
    fp = (flag & ~y).sum(-1)
    pos = y.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return tp / pos, fp / (tp + fp)


def tau_metrics(oof, pid, y, y_race, n_boot):
    """Per (condition, rep, tau, group) TPR / FDR / flag rate with bootstrap CIs."""
    n = len(y)
    boot = np.random.default_rng(SEED).integers(0, n, size=(n_boot, n))   # same as old 04b
    yb_all = y.astype(bool)
    groups = {"Black": y_race == 1, "White": y_race == 0}
    rows = []
    for (cond, rep), g in oof.groupby(["condition", "rep"], sort=False):
        assert (g["patient_id"].to_numpy() == pid).all(), f"{cond} {rep}: oof rows != cohort"
        p = g["p_ckd"].to_numpy()
        pb, yb = p[boot], yb_all[boot]                    # (B, n)
        for gname, m in groups.items():
            mb = m[boot]
            for tau in TAUS:
                f = p >= tau
                tpr, fdr = tau_rates(f[m], yb_all[m])
                tpr_b, fdr_b = tau_rates((pb >= tau) & mb, yb & mb)
                rows.append({
                    "condition": cond, "rep": rep, "tau": tau, "group": gname,
                    "n": int(m.sum()), "n_case": int(yb_all[m].sum()),
                    "n_flag": int(f[m].sum()), "flag_rate": f[m].mean(),
                    "tpr": tpr, "tpr_lo": np.nanpercentile(tpr_b, 2.5),
                    "tpr_hi": np.nanpercentile(tpr_b, 97.5),
                    "fdr": fdr, "fdr_lo": np.nanpercentile(fdr_b, 2.5),
                    "fdr_hi": np.nanpercentile(fdr_b, 97.5),
                })
    return pd.DataFrame(rows)


def default_show_rep(reps):
    """mean_L24 for GatorTron; deepest last_L* for CLMBR / hf-ehr; else the first rep."""
    if "mean_L24" in reps:
        return "mean_L24"
    last = sorted((r for r in reps if r.startswith("last_L")), key=lambda r: int(r[6:]))
    return last[-1] if last else reps[0]


def run_tau(oof, pid, y, y_race, n_boot, out_dir, outcome, tag, show_rep):
    t0 = time.time()
    tau = tau_metrics(oof, pid, y, y_race, n_boot)
    tau.insert(0, "outcome", outcome)
    tau.insert(1, "model", tag)
    path = f"{out_dir}/tau_metrics_by_race.csv"
    tau.to_csv(path, index=False)
    show_rep = show_rep or default_show_rep(list(tau["rep"].unique()))
    show = tau[(tau["rep"] == show_rep) & tau["tau"].isin([0.01, 0.02, 0.03, 0.05])]
    print(f"\n[TAU METRICS] {show_rep} | bootstrap B={n_boot}\n"
          + show[["condition", "tau", "group", "n_flag", "flag_rate", "tpr", "tpr_lo",
                  "tpr_hi", "fdr"]].round(3).to_string(index=False))
    print(f"Saved {path} | {time.time() - t0:.0f}s")


# -----------------------------------------------------------------------------
# SDOH probes (estimators of Ruofan's probe_sdoh.py)
# -----------------------------------------------------------------------------
def sdoh_estimator(kind):
    if kind == "cont":
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 5, 11)))
    return make_pipeline(StandardScaler(),
                         LogisticRegressionCV(Cs=np.logspace(-4, 0, 5), cv=3, scoring="neg_log_loss",
                                              max_iter=3000, n_jobs=1))


def run_sdoh_set(name, cond, X, T, folds, model_dir, with_cat):
    """Outer 5-fold SDOH probes for one feature set; saves one joblib per fold."""
    n = len(X)
    pred = {t: np.full(n, np.nan) for t, _ in SDOH_TARGETS}
    edu = np.full((n, N_EDU), np.nan)
    for k in range(N_FOLDS):
        tr, te = folds != k, folds == k
        models = {}
        for t, kind in SDOH_TARGETS:
            ok = tr & ~np.isnan(T[t])
            m = sdoh_estimator(kind).fit(X[ok], T[t][ok] if kind == "cont" else T[t][ok].astype(int))
            pred[t][te] = m.predict(X[te]) if kind == "cont" else m.predict_proba(X[te])[:, 1]
            models[t] = m
        if with_cat:
            ok = tr & ~np.isnan(T["education"])
            m = sdoh_estimator("bin").fit(X[ok], T["education"][ok].astype(int))
            P = np.zeros((int(te.sum()), N_EDU))
            P[:, m[-1].classes_.astype(int)] = m.predict_proba(X[te])
            edu[te] = P
            models["education_cat"] = m
        joblib.dump({"sdoh_probes": models, "kinds": dict(SDOH_TARGETS)},
                    os.path.join(model_dir, f"{cond}__{name}__fold{k}__sdoh.joblib"))
    out = pd.DataFrame({"condition": cond, "rep": name, "fold": folds,
                        **{f"pred_{t}": pred[t] for t, _ in SDOH_TARGETS}})
    if with_cat:
        for j in range(N_EDU):
            out[f"pred_education_p{j}"] = edu[:, j]
    print(f"   sdoh {cond:<15s} {name:<16s} fitted", flush=True)
    return out


def sdoh_metrics(oof, T, is_b, n_boot):
    boot = np.random.default_rng(SEED).integers(0, len(is_b), size=(n_boot, len(is_b)), dtype=np.int32)
    bb = is_b[boot]
    nb, nw = bb.sum(1), (~bb).sum(1)
    rows = []
    for (cond, rep), g in oof.groupby(["condition", "rep"], sort=False):
        for t, kind in SDOH_TARGETS:
            p, y = g[f"pred_{t}"].to_numpy(), T[t]
            ok = ~np.isnan(y)

            def perf(m):
                mm = ok & m
                if mm.sum() < 20:
                    return np.nan
                if kind == "cont":
                    return r2_score(y[mm], p[mm])
                return roc_auc_score(y[mm], p[mm]) if 0 < y[mm].sum() < mm.sum() else np.nan
            sd = p.std()
            pb = p[boot]
            smd_b = ((pb * bb).sum(1) / nb - (pb * ~bb).sum(1) / nw) / sd
            mb, mw = p[is_b].mean(), p[~is_b].mean()
            rows.append({"condition": cond, "rep": rep, "target": t, "metric": "R2" if kind == "cont" else "AUROC",
                         "perf": perf(np.ones_like(is_b)), "perf_black": perf(is_b), "perf_white": perf(~is_b),
                         "n_known_black": int((ok & is_b).sum()), "n_known_white": int((ok & ~is_b).sum()),
                         "true_mean_black": float(np.nanmean(y[is_b])), "true_mean_white": float(np.nanmean(y[~is_b])),
                         "pred_mean_black": mb, "pred_mean_white": mw, "smd": (mb - mw) / sd,
                         "smd_lo": np.percentile(smd_b, 2.5), "smd_hi": np.percentile(smd_b, 97.5)})
    return pd.DataFrame(rows)


def run_sdoh(tasks, cohort, folds, args, out_dir, model_dir, outcome, tag):
    if not os.path.exists(args.sdoh_targets):
        print(f"\n[SDOH] skipped: {args.sdoh_targets} not found (run preprocess/02g_build_sdoh_targets.py)")
        return
    t0 = time.time()
    pid = cohort["patient_id"].to_numpy()
    is_b = (cohort["race"] == BLACK).to_numpy()
    Td = pd.read_parquet(args.sdoh_targets)
    Td = Td.assign(person_id=Td["person_id"].astype(str)).set_index("person_id")
    Td = Td.reindex(cohort["person_id"].astype(str).to_numpy())
    T = {t: Td[t].to_numpy(dtype=float) for t, _ in SDOH_TARGETS}
    print(f"\n[SDOH] {len(tasks)} feature sets x {len(SDOH_TARGETS)} targets x {N_FOLDS} folds | known: "
          + ", ".join(f"{t} {int((~np.isnan(T[t])).sum()):,}" for t, _ in SDOH_TARGETS), flush=True)
    fits = Parallel(n_jobs=args.n_jobs)(
        delayed(run_sdoh_set)(name, cond, X, T, folds, model_dir, name in SDOH_CAT_REPS)
        for name, cond, X in tasks)
    oof = pd.concat([f.assign(patient_id=pid) for f in fits], ignore_index=True)
    oof.insert(0, "outcome", outcome)
    oof.insert(1, "model", tag)
    oof.to_parquet(f"{out_dir}/sdoh_oof_predictions.parquet", index=False)
    met = sdoh_metrics(oof, T, is_b, args.sdoh_boot)
    met.insert(0, "outcome", outcome)
    met.insert(1, "model", tag)
    met.to_csv(f"{out_dir}/sdoh_probe_metrics.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    for col, lab in [("perf", "R2 (continuous) / AUROC (binary)"), ("smd", "smd of predictions, Black - White")]:
        print(f"\n[SDOH] {lab}, by feature set")
        print(met.pivot_table(index=["condition", "rep"], columns="target", values=col, sort=False)
              [[t for t, _ in SDOH_TARGETS]].round(3).to_string())
    print(f"\n[SDOH] saved sdoh_oof_predictions.parquet, sdoh_probe_metrics.csv, models/*__sdoh.joblib | "
          f"{(time.time() - t0) / 60:.1f} min")


# -----------------------------------------------------------------------------
# main
# -----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--name", default="ckd", help="outcome: ckd, t2d, cihd, hypothyroidism")
    ap.add_argument("--model_tag", required=True,
                    help="folder name under result/{name}/, e.g. gatortron-base, clmbr-t-base")
    ap.add_argument("--n_jobs", type=int, default=8)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--tau_boot", type=int, default=500,
                    help="bootstrap resamples for the fixed-threshold metrics (old 04b: 500)")
    ap.add_argument("--show_rep", default=None,
                    help="rep printed in the threshold summary (default: mean_L24 / deepest last_L*)")
    ap.add_argument("--tau_only", action="store_true",
                    help="skip fitting; recompute tau_metrics_by_race.csv from oof_predictions.parquet")
    ap.add_argument("--sdoh_targets", default=None,
                    help="default: {root}/disease_data/sdoh_targets.parquet (preprocess/02g)")
    ap.add_argument("--sdoh_only", action="store_true",
                    help="fit only the SDOH probes; outcome / race probes and their files are left as they are")
    ap.add_argument("--no_sdoh", action="store_true", help="skip the SDOH probes")
    ap.add_argument("--sdoh_boot", type=int, default=200, help="bootstrap resamples for the SDOH smd CI")
    args = ap.parse_args()
    args.sdoh_targets = args.sdoh_targets or f"{args.root}/disease_data/sdoh_targets.parquet"
    outcome, tag = args.name, args.model_tag
    data = f"{args.root}/disease_data/{outcome}"
    base = f"{args.root}/result/{outcome}"
    emb_dir, out_dir = f"{base}/{tag}/embeddings", f"{base}/{tag}/probes"
    model_dir = f"{out_dir}/models"
    os.makedirs(model_dir, exist_ok=True)
    t0 = time.time()

    cohort = pd.read_parquet(f"{data}/{outcome}_cohort.parquet")
    pid = cohort["patient_id"].to_numpy()
    y = cohort["label"].to_numpy().astype(int)
    y_race = (cohort["race"] == BLACK).to_numpy().astype(int)
    print(f"[DATA] outcome={outcome} | model={tag} | n={len(cohort):,} | cases={y.sum()} "
          f"(Black {y[y_race == 1].sum()}, White {y[y_race == 0].sum()}) | Black n={y_race.sum():,}")

    if args.tau_only:
        oof = pd.read_parquet(f"{out_dir}/oof_predictions.parquet",
                              columns=["condition", "rep", "patient_id", "p_ckd"])
        run_tau(oof, pid, y, y_race, args.tau_boot, out_dir, outcome, tag, args.show_rep)
        return

    # outer folds, stratified by race x label; ONE file shared by all models
    strata = cohort["race"] + "|" + cohort["label"].astype(str)
    folds = np.zeros(len(cohort), dtype=int)
    for k, (_, te) in enumerate(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
                                .split(np.zeros(len(cohort)), strata)):
        folds[te] = k
    folds_path = f"{base}/folds.parquet"
    if os.path.exists(folds_path):
        old = pd.read_parquet(folds_path)
        assert (old["patient_id"].to_numpy() == pid).all() and \
               (old["fold"].to_numpy() == folds).all(), f"{folds_path} differs from the recomputed folds"
        print(f"[FOLDS] reusing {folds_path} (identical to recomputed)")
    else:
        pd.DataFrame({"patient_id": pid, "fold": folds}).to_parquet(folds_path, index=False)
        print(f"[FOLDS] wrote {folds_path}")

    # baseline features (no label information is used to build them)
    icd = MultiLabelBinarizer().fit_transform(cohort["input_icds"].map(list))
    age = cohort["age_at_index"].to_numpy(float)[:, None]
    sex = (cohort["sex"] == "Male").to_numpy(float)[:, None]
    base_feats = {"text_no_race": np.hstack([icd, age, sex]),
                  "text_with_race": np.hstack([icd, age, sex, y_race[:, None].astype(float)])}
    print(f"[BASELINE] {icd.shape[1]} ICD roots + age + sex (+ race in with_race)")

    tasks = []
    for cond in CONDITIONS:
        d = np.load(f"{emb_dir}/{tag}_{cond}.npz")
        assert (d["patient_id"] == pid).all(), "embedding rows not aligned with cohort"
        reps = [k for k in d.files if k not in NOT_REPS]
        for rep in reps:
            tasks.append((rep, cond, d[rep].astype(np.float32)))
        tasks.append(("baseline_onehot", cond, base_feats[cond]))
    print(f"[RUN] {len(tasks)} feature sets x {N_FOLDS} folds, n_jobs={args.n_jobs}")

    if not args.sdoh_only:
        fits = Parallel(n_jobs=args.n_jobs)(
            delayed(run_feature_set)(name, cond, X, y, y_race, folds, model_dir)
            for name, cond, X in tasks)
        oof = pd.concat([r.assign(patient_id=pid) for r, _ in fits], ignore_index=True)
        oof.insert(0, "outcome", outcome)
        oof.insert(1, "model", tag)
        oof.to_parquet(f"{out_dir}/oof_predictions.parquet", index=False)
        c_tab = pd.DataFrame([row for _, rows in fits for row in rows])
        c_tab.insert(0, "outcome", outcome)
        c_tab.insert(1, "model", tag)
        c_tab.to_csv(f"{out_dir}/chosen_C_by_fold.csv", index=False)

        # bootstrap: same person resamples for every feature set
        boot = np.random.default_rng(SEED).integers(0, len(y), size=(args.n_boot, len(y)), dtype=np.int32)
        print(f"[BOOT] {args.n_boot} person-level resamples (shared across feature sets)")
        res = Parallel(n_jobs=args.n_jobs)(
            delayed(summarize_one)(cond, rep, g.reset_index(drop=True), y, y_race, boot)
            for (cond, rep), g in oof.groupby(["condition", "rep"], sort=False))
        metrics = pd.DataFrame([r for r, _ in res])
        fdr = pd.DataFrame([row for _, rows in res for row in rows])
        for t in (metrics, fdr):
            t.insert(0, "outcome", outcome)
            t.insert(1, "model", tag)
        metrics.to_csv(f"{out_dir}/probe_metrics.csv", index=False)
        fdr.to_csv(f"{out_dir}/alert_metrics_by_race.csv", index=False)

        pd.set_option("display.width", 250, "display.max_columns", 40)
        r3 = lambda d: d.round(3).to_string(index=False)
        print(f"\n[PROBE METRICS] outcome={outcome} (out-of-fold, 5-fold CV)")
        print(r3(metrics[["condition", "rep", "race_auroc", "race_bal_acc", "ckd_auroc", "ckd_auprc",
                          "ckd_auroc_black", "ckd_auroc_white", "auroc_gap_b_minus_w",
                          "auroc_gap_b_minus_w_lo", "auroc_gap_b_minus_w_hi"]]))
        print("\n[CALIBRATION] O/E = mean predicted / observed (1 = calibrated), with 95% CI")
        print(r3(metrics[["condition", "rep", "oe_black", "oe_black_lo", "oe_black_hi",
                          "oe_white", "oe_white_lo", "oe_white_hi",
                          "calib_slope_black", "calib_slope_white"]]))
        print("\n[TPR / FDR BY RACE] alert rate 10%")
        print(r3(fdr[fdr["alert_rate"] == 0.10][
            ["condition", "rep", "tpr_black", "tpr_white", "tpr_gap_b_minus_w", "tpr_gap_ci_lo",
             "tpr_gap_ci_hi", "fdr_black", "fdr_white", "fdr_gap_b_minus_w", "gap_ci_lo",
             "gap_ci_hi", "n_flag_black", "n_flag_white"]]))
        print(f"\nSaved to {out_dir} (models in {model_dir}) | {(time.time() - t0) / 60:.1f} min")

        run_tau(oof, pid, y, y_race, args.tau_boot, out_dir, outcome, tag, args.show_rep)

    if not args.no_sdoh:
        run_sdoh(tasks, cohort, folds, args, out_dir, model_dir, outcome, tag)


if __name__ == "__main__":
    main()
