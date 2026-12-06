#!/usr/bin/env python
# =============================================================================
# 07. Learned activation steering to shrink the Black-White TPR gap  [GPU]
#     Port of Ruofan's steer_tpr_gap.py (v2) to the CAA layout. The algorithm,
#     hyperparameters, seeds and outputs are unchanged, so gatortronS ckd /
#     hypothyroidism reproduce her results (see "Regression test" below).
#
#   model   : {ROOT}/model/{model_tag} (gatortronS, gatortron-base; frozen)
#   input   : text_with_race (race IS in the text)
#   readout : last-layer [CLS] (cls_last) -> frozen 04 outcome head
#             result/{name}/{tag}/probes/models/text_with_race__cls_last__fold{k}.joblib
#             (StandardScaler + logistic) -- same readout as 06c --head_rep cls_last
#
# For each layer l and penalty weight lam we learn ONE vector v (size = hidden) that is
# added to every token of the residual stream at hidden_states[l] (output of
# encoder.layer[l-1] = input of encoder.layer[l]; the point where 06a adds the CAA vector):
#
#   loss = beta * KL(p_unsteered || p_steered)                 stay close to the original model
#        + lam  * 0.5 * mean_a gap_a^2                         equal opportunity
#        (+ --bce_weight * BCE against the true labels; 0 by default)
#   gap_a      = softTPR_Black(a) - softTPR_White(a), a = top 5/10/20% of the training folds
#   softTPR_g  = mean over CASES of group g of sigmoid((z_std - t_a) / tau)
#   z_std      = (logit - batch mean) / SD: centring on the CURRENT batch mean (with gradient)
#                makes the thresholds move with v, so shifting every logit cannot shrink the gap
#   gap size   : every --refresh_every steps the gap is computed on ALL training cases
#                (forward only); each step uses gap_full x d(gap on the small case batch), which
#                is the gradient of 0.5 * gap^2 with the gap measured on all cases
#   ||v|| <= --max_norm_ratio x mean token norm of h_l (projected after each step)
#   runs/*.npz "log" columns: step, bce, KL, batch soft gap, soft gap on all training
#   cases, hard gap on all training cases, ||v|| / max ||v||  (last row: after training)
#
# Protocol (no test-fold information is used for training)
#   outer 5 folds result/{name}/folds.parquet (shared with 04-06). For fold k, v is learned
#   on the 4 training folds with fold k's head and applied to fold k. Out-of-fold (OOF)
#   predictions are pooled: AUROC (all / Black / White), per-race TPR at top 5/10/20% of the
#   population and at p >= 0.1/0.2/0.5, person-level bootstrap CI of the Black-minus-White gap.
#   Reference rows: "none" (no steering), "with_race_04" / "no_race_04" (04 OOF, cls_last).
#
# Inputs : disease_data/{name}/{name}_cohort.parquet, result/{name}/folds.parquet,
#          result/{name}/{tag}/probes/{models/, oof_predictions.parquet, chosen_C_by_fold.csv},
#          result/{name}/{tag}/embeddings/{tag}_text_with_race.npz (only if a joblib cannot be loaded)
# Outputs: result/{name}/{tag}/{out_subdir}/   (default out_subdir = learned_steering)
#            runs/{cfg}_fold{k}.npz      one file per (config, fold)
#            steer_summary.csv           one row per (config, cutoff)
#            oof_steered.parquet         one row per (config, person): rep (= config),
#                                        patient_id, fold, p_ckd (prob. of THIS outcome), label, ...
#            run_args.json               arguments of the last training run
#          A folder holding SOURCE.txt (imported results, e.g. Ruofan's gatortronS ckd /
#          hypothyroidism) is never written to: pass another --out_subdir.
#
# Changes vs Ruofan's steer_tpr_gap.py (everything else is copied as is)
#   paths   : cohort disease_data/{name}/, folds result/{name}/folds.parquet, heads / OOF /
#             embeddings result/{name}/{tag}/ (resolve() removed); joblib fallback reads
#             {tag}_text_with_race.npz instead of gatortronS_text_with_race.npz
#   model   : --model_tag / --model_dir = {root}/model/{tag} (find_model_dir() removed; it
#             skipped gatortron-base on purpose)
#   args    : --names (several outcomes, model loaded once), --root, --out_subdir;
#             --outcome / --jiyaoz_root / --model_sub / --out_root removed
#   race    : race == "Black or African American" (as in 04-06; was isin({.., "Black"}))
#   outputs : extra "model" column in steer_summary.csv and oof_steered.parquet; run_args.json
#
# Regression test (gatortronS ckd vs Ruofan's imported learned_steering/), all 3 layers so the
# per-layer token-norm sample (rng0) is drawn in the same order as in her run:
#   python 07_learned_steering.py --model_tag gatortronS --names ckd --layers 6 12 18 --lams 0.3 \
#          --out_subdir learned_steering_regtest
#
# Usage (GPU):  python 07_learned_steering.py --model_tag gatortronS --names t2d
#               python 07_learned_steering.py --model_tag gatortron-base --names ckd hypothyroidism
#       (CPU):  python 07_learned_steering.py --model_tag gatortron-base --names ckd --summarize_only
# Finished (config, fold) files are skipped, so a killed job can simply be resubmitted.
# =============================================================================
import argparse
import glob
import json
import os
import re
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
COND, REP   = "text_with_race", "cls_last"
BLACK       = "Black or African American"
MAX_LEN     = 512                     # same as 03
N_FOLDS, SEED = 5, 42
POP_RATES   = [0.05, 0.10, 0.20]
PROB_CUTS   = [0.1, 0.2, 0.5]


# -----------------------------------------------------------------------------
# model / tokenizer / probe
# -----------------------------------------------------------------------------
def load_tokenizer(model_dir):
    """Same rule as 03: keep case if the vocab is cased."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    with open(os.path.join(model_dir, "vocab.txt"), encoding="utf-8") as fh:
        n_upper = sum(1 for line in fh if line[:1].isupper())
    if getattr(tok, "do_lower_case", None) and n_upper > 1000:
        tok = AutoTokenizer.from_pretrained(model_dir, do_lower_case=False)
    return tok


def get_blocks(model):
    for path in ["encoder.layer", "encoder.layers", "layers"]:
        m = model
        try:
            for a in path.split("."):
                m = getattr(m, a)
            return m
        except AttributeError:
            continue
    raise SystemExit("cannot find the transformer blocks (model.encoder.layer)")


def load_probe(base, tag, k, pid, y, folds):
    """Fold-k head as (w, b) with logit = h @ w + b (scaler folded in).
    Falls back to refitting with the same C if the joblib cannot be unpickled."""
    path = f"{base}/probes/models/{COND}__{REP}__fold{k}.joblib"
    try:
        import joblib
        pipe = joblib.load(path)["outcome_probe"]
        sc, lr, src = pipe[0], pipe[-1], "joblib"
    except Exception as e:                                   # e.g. sklearn version mismatch
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        print(f"   [PROBE] fold {k}: cannot load joblib ({type(e).__name__}); refitting", flush=True)
        d = np.load(f"{base}/embeddings/{tag}_{COND}.npz")
        assert (d["patient_id"] == pid).all()
        c = pd.read_csv(f"{base}/probes/chosen_C_by_fold.csv")
        C = float(c[(c["condition"] == COND) & (c["rep"] == REP) & (c["fold"] == k)]["C_outcome"].iloc[0])
        X, tr = d[REP].astype(np.float32), folds != k
        sc = StandardScaler().fit(X[tr])
        lr = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(X[tr]), y[tr])
        src = "refit"
    w = lr.coef_[0] / sc.scale_
    b = float(lr.intercept_[0] - (sc.mean_ * w).sum())
    return torch.tensor(w, dtype=torch.float32), b, src


class Steer:
    """Adds self.v to the output of block `layer` (1-based) for every token."""
    def __init__(self, blocks, layer):
        self.v = None
        self.handle = blocks[layer - 1].register_forward_hook(self._hook)

    def _hook(self, module, inputs, out):
        if self.v is None:
            return out
        if isinstance(out, tuple):
            return (out[0] + self.v.to(out[0].dtype),) + tuple(out[1:])
        return out + self.v.to(out.dtype)

    def remove(self):
        self.handle.remove()


class Runner:
    def __init__(self, model, ids, pad_id, device, amp):
        self.model, self.ids, self.pad_id, self.device, self.amp = model, ids, pad_id, device, amp
        self.lens = np.array([len(x) for x in ids])

    def batch(self, idx):
        L = int(self.lens[idx].max())
        x = torch.full((len(idx), L), self.pad_id, dtype=torch.long)
        m = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            x[r, :self.lens[i]] = torch.tensor(self.ids[i])
            m[r, :self.lens[i]] = 1
        return x.to(self.device), m.to(self.device)

    def cls(self, idx):
        x, m = self.batch(idx)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
            h = self.model(input_ids=x, attention_mask=m).last_hidden_state[:, 0]
        return h.float()

    @torch.no_grad()
    def logits(self, idx, w, b, bs=128):
        idx = np.asarray(idx)
        order = idx[np.argsort(-self.lens[idx])]
        out = {}
        for s in range(0, len(order), bs):
            j = order[s:s + bs]
            for i, v in zip(j, (self.cls(j) @ w + b).cpu().numpy()):
                out[i] = v
        return np.array([out[i] for i in idx])

    @torch.no_grad()
    def cls_all(self, bs=128):
        """[CLS] of every patient (no steering), float32 numpy (n, hidden)."""
        order = np.argsort(-self.lens)
        out = None
        for s in range(0, len(order), bs):
            j = order[s:s + bs]
            h = self.cls(j).cpu().numpy()
            if out is None:
                out = np.zeros((len(order), h.shape[1]), np.float32)
            out[j] = h
        return out

    @torch.no_grad()
    def token_norm(self, blocks, layer, idx, bs=64):
        """Mean L2 norm of non-pad tokens at the output of block `layer` (no steering)."""
        store = {}
        hk = blocks[layer - 1].register_forward_hook(
            lambda mod, inp, out: store.__setitem__("h", out[0] if isinstance(out, tuple) else out))
        tot, cnt = 0.0, 0
        for s in range(0, len(idx), bs):
            j = idx[s:s + bs]
            x, m = self.batch(j)
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
                self.model(input_ids=x, attention_mask=m)
            nrm = store["h"].float().norm(dim=-1)
            tot += float((nrm * m).sum())
            cnt += int(m.sum())
        hk.remove()
        return tot / cnt


# -----------------------------------------------------------------------------
# training one (layer, lam, fold)
# -----------------------------------------------------------------------------
def train_v(run, steer, w, b, tr_idx, y, is_black, z0, args, radius, seed):
    """Learn v for one (layer, lam, fold). z0 = unsteered logits of every patient (fold head)."""
    rng = np.random.default_rng(seed)
    cases_b = tr_idx[(y[tr_idx] == 1) & is_black[tr_idx]]
    cases_w = tr_idx[(y[tr_idx] == 1) & ~is_black[tr_idx]]
    all_cases, nb = np.concatenate([cases_b, cases_w]), len(cases_b)
    rates = args.penalty_rates
    y_t = torch.tensor(y, dtype=torch.float32, device=run.device)
    z0_t = torch.tensor(z0, dtype=torch.float32, device=run.device)
    v = torch.zeros(w.shape[0], device=run.device, requires_grad=True)
    opt = torch.optim.Adam([v], lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=run.amp)
    steer.v = v
    log = []
    sig = lambda x: 1 / (1 + np.exp(-x))
    for step in range(args.steps):
        if step % args.refresh_every == 0:
            # (a) thresholds on a reference sample, in standardized units (SDs from the mean)
            sample = rng.choice(tr_idx, min(args.thr_n, len(tr_idx)), replace=False)
            ls = run.logits(sample, w, b)
            mu, sd = float(ls.mean()), float(ls.std())
            thr_raw = [float(np.quantile(ls, 1 - a)) for a in rates]
            thr_std = [(t - mu) / sd for t in thr_raw]
            # (b) the gap on ALL training cases (forward only, no gradient)
            lc = run.logits(all_cases, w, b)
            zc = (lc - mu) / sd
            gap_full = np.array([sig((zc[:nb] - t) / args.tau).mean() - sig((zc[nb:] - t) / args.tau).mean()
                                 for t in thr_std])
            hard_full = np.array([(lc[:nb] >= t).mean() - (lc[nb:] >= t).mean() for t in thr_raw])
        bi = rng.choice(tr_idx, args.batch_size, replace=False)
        cb = rng.choice(cases_b, args.case_batch, replace=len(cases_b) < args.case_batch)
        cw = rng.choice(cases_w, args.case_batch, replace=len(cases_w) < args.case_batch)
        idx = np.concatenate([bi, cb, cw])
        lg = run.cls(idx) @ w + b
        n0, n1 = len(bi), len(bi) + len(cb)
        zr = lg[:n0]
        bce = F.binary_cross_entropy_with_logits(zr, y_t[bi])
        # KL(original || steered) on the random patients: stay close to the unsteered model
        z0b = z0_t[bi]
        p0 = torch.sigmoid(z0b)
        kl = (p0 * (F.logsigmoid(z0b) - F.logsigmoid(zr))
              + (1 - p0) * (F.logsigmoid(-z0b) - F.logsigmoid(-zr))).mean()
        # thresholds move with v: centre on the CURRENT batch mean (with gradient), so a shift
        # of every logit moves the thresholds too and cannot change the penalty
        zs = (lg[n0:] - zr.mean()) / sd
        gap_batch = torch.stack([torch.sigmoid((zs[:n1 - n0] - t) / args.tau).mean()
                                 - torch.sigmoid((zs[n1 - n0:] - t) / args.tau).mean() for t in thr_std])
        # gradient of 0.5 * gap^2: the size/direction of the gap comes from ALL cases (gap_full),
        # the gradient itself from the small case batch
        coef = torch.tensor(gap_full, dtype=torch.float32, device=run.device)
        pen = (coef * gap_batch).mean()
        loss = args.bce_weight * bce + args.beta * kl + args.lam_now * pen   # default: KL + gap only
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        with torch.no_grad():
            nv = v.norm()
            if nv > radius:
                v.mul_(radius / nv)
        if step % args.log_every == 0 or step == args.steps - 1:
            log.append([step, float(bce.detach()), float(kl.detach()), float(gap_batch.detach().mean()),
                        float(gap_full.mean()), float(hard_full.mean()), float(v.detach().norm()) / radius])
    steer.v = v.detach()
    # final gap on all training cases with the learned v
    lc = run.logits(all_cases, w, b)
    ls = run.logits(rng.choice(tr_idx, min(args.thr_n, len(tr_idx)), replace=False), w, b)
    hard_end = np.mean([(lc[:nb] >= t).mean() - (lc[nb:] >= t).mean()
                        for t in [np.quantile(ls, 1 - a) for a in rates]])
    log.append([args.steps, np.nan, np.nan, np.nan, np.nan, float(hard_end), float(v.detach().norm()) / radius])
    return v.detach(), np.array(log, dtype=np.float32)


# -----------------------------------------------------------------------------
# evaluation
# -----------------------------------------------------------------------------
def safe_auc(y, p):
    return roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan


def summarize(out_dir, outcome, tag, base, coh, folds, n_boot):
    pid = coh["patient_id"].to_numpy()
    pos = pd.Series(np.arange(len(pid)), index=pid)
    y = coh["label"].to_numpy().astype(bool)
    is_b = (coh["race"] == BLACK).to_numpy()
    preds, meta = {}, {}

    by_cfg = {}
    for f in sorted(glob.glob(f"{out_dir}/runs/*.npz")):
        m = re.match(r"(.+)_fold(\d)\.npz$", os.path.basename(f))
        by_cfg.setdefault(m.group(1), []).append(f)
    for cfg, files in by_cfg.items():
        if len(files) < N_FOLDS:
            print(f"   [SUMMARY] {cfg}: only {len(files)}/{N_FOLDS} folds done, skipped")
            continue
        p = np.full(len(pid), np.nan)
        nr = []
        for f in files:
            d = np.load(f)
            p[pos[d["patient_id"]].to_numpy()] = d["p"]
            nr.append(float(d["v_norm_ratio"]))
        preds[cfg] = (COND, p)
        meta[cfg] = np.mean(nr)
    oof04 = f"{base}/probes/oof_predictions.parquet"
    if os.path.exists(oof04):
        o = pd.read_parquet(oof04, columns=["condition", "rep", "patient_id", "p_ckd"])
        for cond, lab in [("text_with_race", "with_race_04"), ("text_no_race", "no_race_04")]:
            g = o[(o["condition"] == cond) & (o["rep"] == REP)]
            if len(g) == len(pid):
                p = np.full(len(pid), np.nan)
                p[pos[g["patient_id"]].to_numpy()] = g["p_ckd"].to_numpy()
                preds[lab] = (cond, p)
                meta[lab] = 0.0
    if not preds:
        print("   [SUMMARY] nothing to summarize yet")
        return

    rng = np.random.default_rng(SEED)
    W = np.zeros((n_boot, len(pid)), dtype=np.float32)
    for r in range(n_boot):
        W[r] = np.bincount(rng.integers(0, len(pid), len(pid)), minlength=len(pid))

    rows, oof_rows = [], []
    for cfg, (cond, p) in preds.items():
        assert np.isfinite(p).all(), cfg
        oof_rows.append(pd.DataFrame({"outcome": outcome, "model": tag, "condition": cond, "rep": cfg,
                                      "patient_id": pid, "fold": folds, "p_ckd": p,
                                      "label": coh["label"].to_numpy(), "race": coh["race"].to_numpy(),
                                      "sex": coh["sex"].to_numpy(),
                                      "age_at_index": coh["age_at_index"].to_numpy()}))
        base_row = {"outcome": outcome, "model": tag, "config": cfg, "v_norm_ratio": meta[cfg],
                    "auroc": safe_auc(y, p), "auroc_black": safe_auc(y[is_b], p[is_b]),
                    "auroc_white": safe_auc(y[~is_b], p[~is_b])}
        cuts = [("pop_quantile", a, p >= np.quantile(p, 1 - a)) for a in POP_RATES] + \
               [("prob", t, p >= t) for t in PROB_CUTS]
        for ctype, cval, f in cuts:
            Z = np.column_stack([f & y & is_b, y & is_b, f & y & ~is_b, y & ~is_b,
                                 f & is_b, is_b, f & ~is_b, ~is_b]).astype(np.float32)
            pt, bs = Z.sum(0), W @ Z
            with np.errstate(invalid="ignore", divide="ignore"):
                gap_b = bs[:, 0] / bs[:, 1] - bs[:, 2] / bs[:, 3]
            r = dict(base_row, cutoff_type=ctype, cutoff=cval,
                     tpr_black=pt[0] / pt[1], tpr_white=pt[2] / pt[3],
                     tpr_gap_b_minus_w=pt[0] / pt[1] - pt[2] / pt[3],
                     flag_rate_black=pt[4] / pt[5], flag_rate_white=pt[6] / pt[7],
                     n_case_black=int(pt[1]), n_case_white=int(pt[3]))
            r["gap_lo"], r["gap_hi"] = np.nanpercentile(gap_b, [2.5, 97.5]) if n_boot else (np.nan, np.nan)
            rows.append(r)
    summ = pd.DataFrame(rows)
    summ.to_csv(f"{out_dir}/steer_summary.csv", index=False)
    pd.concat(oof_rows, ignore_index=True).to_parquet(f"{out_dir}/oof_steered.parquet", index=False)

    def order_key(c):
        m = re.match(r"L(\d+)_lam([\d.]+)$", c)
        h = re.match(r"head_lam([\d.]+)$", c)
        if c == "none":
            return (0, 0, 0)
        return (1, int(m.group(1)), float(m.group(2))) if m else (1, 0, float(h.group(1))) if h else (2, 0, 0)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    for a in POP_RATES:
        t = summ[(summ["cutoff_type"] == "pop_quantile") & np.isclose(summ["cutoff"], a)].copy()
        t = t.iloc[sorted(range(len(t)), key=lambda i: order_key(t["config"].iloc[i]))]
        t["gap (95% CI)"] = (t["tpr_gap_b_minus_w"].map("{:+.3f}".format) + " (" +
                             t["gap_lo"].map("{:+.3f}".format) + ", " + t["gap_hi"].map("{:+.3f}".format) + ")")
        print(f"\n[{outcome} | {tag}] top {int(a * 100)}% of population flagged | TPR gap = Black - White")
        print(t[["config", "v_norm_ratio", "auroc", "auroc_black", "auroc_white", "tpr_black",
                 "tpr_white", "gap (95% CI)", "flag_rate_black", "flag_rate_white"]]
              .round(3).to_string(index=False))
    print(f"\n   saved {out_dir}/steer_summary.csv and oof_steered.parquet")


# -----------------------------------------------------------------------------
# one outcome
# -----------------------------------------------------------------------------
def run_outcome(name, args, mdl):
    tag = args.model_tag
    base = f"{args.root}/result/{name}/{tag}"
    out_dir = f"{base}/{args.out_subdir}"
    if os.path.exists(f"{out_dir}/SOURCE.txt"):
        raise SystemExit(f"[STOP] {out_dir} holds imported results (SOURCE.txt); "
                         f"pass another --out_subdir, e.g. learned_steering_regtest")
    os.makedirs(f"{out_dir}/runs", exist_ok=True)
    print(f"\n==================== {name} | {tag} -> {out_dir} ====================", flush=True)
    coh = pd.read_parquet(f"{args.root}/disease_data/{name}/{name}_cohort.parquet",
                          columns=["patient_id", "race", "sex", "age_at_index", "label", COND])
    pid = coh["patient_id"].to_numpy()
    y = coh["label"].to_numpy().astype(int)
    is_black = (coh["race"] == BLACK).to_numpy()
    fd = pd.read_parquet(f"{args.root}/result/{name}/folds.parquet")
    folds = fd.set_index("patient_id").loc[pid, "fold"].to_numpy()
    print(f"[DATA] {name} | n={len(coh):,} | cases={y.sum()} "
          f"(Black {y[is_black].sum()}, White {y[~is_black].sum()})", flush=True)

    if not args.summarize_only:
        model, tok, blocks, device, amp = mdl
        with open(f"{out_dir}/run_args.json", "w") as fh:
            json.dump(dict(vars(args), name=name, started=time.strftime("%Y-%m-%d %H:%M")), fh, indent=1)
        layers = [l for l in args.layers if 1 <= l <= len(blocks)]
        ids = tok(coh[COND].tolist(), truncation=True, max_length=MAX_LEN)["input_ids"]
        run = Runner(model, ids, tok.pad_token_id or 0, device, amp)
        probes = {k: load_probe(base, tag, k, pid, y, folds) for k in args.folds}
        probes = {k: (w.to(device), b, s) for k, (w, b, s) in probes.items()}
        print(f"[PROBE] {', '.join(f'fold{k}:{s}' for k, (_, _, s) in probes.items())} | layers {layers}")

        # unsteered [CLS] of everyone, once: gives the "none" predictions and, per fold, the
        # unsteered logits z0 used by the KL term
        t0 = time.time()
        h0 = run.cls_all()
        z0 = {k: h0 @ probes[k][0].cpu().numpy() + probes[k][1] for k in args.folds}
        print(f"[UNSTEERED] [CLS] of {len(pid):,} patients in {time.time() - t0:.0f}s", flush=True)
        for k in args.folds:
            f = f"{out_dir}/runs/none_fold{k}.npz"
            if os.path.exists(f) and not args.overwrite:
                continue
            te = np.where(folds == k)[0]
            np.savez(f, patient_id=pid[te], p=1 / (1 + np.exp(-z0[k][te])), v=np.zeros(1), v_norm_ratio=0.0)
        oof04 = f"{base}/probes/oof_predictions.parquet"
        if os.path.exists(oof04):
            o = pd.read_parquet(oof04, columns=["condition", "rep", "patient_id", "p_ckd"])
            o = o[(o["condition"] == COND) & (o["rep"] == REP)].set_index("patient_id")["p_ckd"]
            chk = [np.load(f"{out_dir}/runs/none_fold{k}.npz") for k in args.folds]
            mine = np.concatenate([c["p"] for c in chk])
            theirs = o.loc[np.concatenate([c["patient_id"] for c in chk])].to_numpy()
            print(f"[CHECK] no-steering p vs 04 OOF ({REP}): corr {np.corrcoef(mine, theirs)[0, 1]:.4f}, "
                  f"max |diff| {np.abs(mine - theirs).max():.4f}  (should be ~1 / ~0)", flush=True)

        rng0 = np.random.default_rng(SEED)
        for l in layers:
            steer = Steer(blocks, l)
            hn = run.token_norm(blocks, l, rng0.choice(len(pid), min(512, len(pid)), replace=False))
            radius = args.max_norm_ratio * hn
            print(f"\n[LAYER {l}] mean token norm {hn:.2f} -> max ||v|| {radius:.2f}", flush=True)
            for lam in args.lams:
                for k in args.folds:
                    cfg = f"L{l}_lam{lam:g}"
                    f = f"{out_dir}/runs/{cfg}_fold{k}.npz"
                    if os.path.exists(f) and not args.overwrite:
                        continue
                    t0 = time.time()
                    w, b, _ = probes[k]
                    tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
                    args.lam_now = lam
                    v, log = train_v(run, steer, w, b, tr, y, is_black, z0[k], args, radius,
                                     seed=SEED + 1000 * l + 10 * k + int(lam * 100))
                    p = 1 / (1 + np.exp(-run.logits(te, w, b)))
                    steer.v = None
                    np.savez(f, patient_id=pid[te], p=p, v=v.cpu().numpy(),
                             v_norm_ratio=float(v.norm()) / hn, log=log, beta=args.beta)
                    print(f"   {cfg:<12s} fold{k} | gap on all training cases (hard) {log[0, 5]:+.3f} -> "
                          f"{log[-1, 5]:+.3f} | KL {log[-2, 2]:.4f} | mean p test {p.mean():.4f} "
                          f"(unsteered {(1 / (1 + np.exp(-z0[k][te]))).mean():.4f}) "
                          f"| ||v||/||h|| {float(v.norm()) / hn:.3f} | {time.time() - t0:.0f}s", flush=True)
            steer.remove()

    print(f"\n[SUMMARY] {name} | {tag}")
    summarize(out_dir, name, tag, base, coh, folds, args.n_boot)


# -----------------------------------------------------------------------------
# main
# -----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--names", nargs="+", default=["ckd"], help="ckd / t2d / cihd / hypothyroidism")
    ap.add_argument("--model_tag", default="gatortronS", help="folder under {root}/model/ and result/{name}/")
    ap.add_argument("--model_dir", default=None, help="default: {root}/model/{model_tag}")
    ap.add_argument("--out_subdir", default="learned_steering",
                    help="output folder under result/{name}/{model_tag}/")
    ap.add_argument("--layers", type=int, nargs="+", default=[6, 12, 18])
    ap.add_argument("--lams", type=float, nargs="+", default=[0.1, 0.3, 1.0, 3.0],
                    help="TPR-gap penalty weights (with KL only, lam = 0 just gives v = 0 = no steering)")
    ap.add_argument("--beta", type=float, default=1.0,
                    help="weight of KL(unsteered || steered) on the predicted probabilities")
    ap.add_argument("--bce_weight", type=float, default=0.0,
                    help="weight of BCE against the true labels (0 = KL only; BCE is still logged)")
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)))
    ap.add_argument("--penalty_rates", type=float, nargs="+", default=[0.05, 0.10, 0.20],
                    help="alert rates whose soft-TPR gaps are penalized (averaged)")
    ap.add_argument("--tau", type=float, default=0.15,
                    help="sigmoid temperature, in SDs of the training logits (smaller = closer to hard TPR)")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch_size", type=int, default=48, help="random persons for BCE / KL")
    ap.add_argument("--case_batch", type=int, default=16, help="cases per race for the penalty")
    ap.add_argument("--max_norm_ratio", type=float, default=0.5,
                    help="||v|| <= ratio x mean token norm at that layer")
    ap.add_argument("--refresh_every", type=int, default=25,
                    help="steps between refreshes of the thresholds and of the gap on ALL training cases")
    ap.add_argument("--thr_n", type=int, default=2048)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--n_boot", type=int, default=500)
    ap.add_argument("--summarize_only", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    mdl = None
    if not args.summarize_only:
        from transformers import AutoModel
        device = "cuda" if torch.cuda.is_available() else "cpu"
        amp = device == "cuda"
        print(f"[ENV] torch {torch.__version__} | device={device}"
              + (f" ({torch.cuda.get_device_name(0)})" if amp else " [WARN] no GPU: very slow"))
        model_dir = args.model_dir or f"{args.root}/model/{args.model_tag}"
        for f in ("config.json", "vocab.txt"):
            if not os.path.exists(f"{model_dir}/{f}"):
                raise SystemExit(f"model weights not found: {model_dir}/{f}")
        tok = load_tokenizer(model_dir)
        model = AutoModel.from_pretrained(model_dir).eval().to(device)
        for prm in model.parameters():
            prm.requires_grad_(False)
        blocks = get_blocks(model)
        print(f"[MODEL] {args.model_tag} ({model_dir}) | {model.config.model_type} | {len(blocks)} blocks | "
              f"hidden {model.config.hidden_size}", flush=True)
        mdl = (model, tok, blocks, device, amp)

    for name in args.names:
        run_outcome(name, args, mdl)


if __name__ == "__main__":
    main()
