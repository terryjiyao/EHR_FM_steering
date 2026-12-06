#!/usr/bin/env python
# =============================================================================
# 07 (femr). Learned activation steering to shrink the Black-White TPR gap
#            inside CLMBR-T-base / MOTOR-T-base  [GPU; CPU works but is slow]
#
#   Same method as gatortron/07_learned_steering.py (Ruofan's v2): train_v() and
#   summarize() are copied unchanged; only the model "backend" differs:
#
#                    gatortron/07                       femr/07 (this file)
#   input            text_with_race (text)              text_with_race events (race code) from
#                                                       disease_data/{name}/{tag}_snomed_input.parquet,
#                                                       built with 03's load_events / make_patients
#   model            transformers AutoModel             03's Encoder (femr FEMRModel), loaded like 06a
#   vector added     output of encoder.layer[l-1]       output of transformer.layers[l-1] (femr adds the
#                                                       residual outside each layer, x = x + layer(x), so
#                                                       this shifts the residual ENTERING layer l by v at
#                                                       every token: the point where femr 06a adds CAA v)
#   layers           6 12 18                            3 6 9 (femr 06a default)
#   readout          last-layer [CLS] -> cls_last head  final representation (out_norm) of the LAST token
#                                                       of the person -> 04 head last_L12 (femr 06c default)
#   precision        fp16 autocast                      fp32 (as femr 03 / 06a)
#
#   loss = beta * KL(p_unsteered || p_steered) + lam * 0.5 * mean_a gap_a^2   (see gatortron/07)
#   Protocol: outer 5 folds result/{name}/folds.parquet; v of fold k learned on the 4 training
#   folds with fold k's head, applied to fold k; OOF pooled; same seeds as gatortron/07.
#
# Inputs : disease_data/{name}/{name}_cohort.parquet, disease_data/{name}/{tag}_snomed_input.parquet,
#          result/{name}/folds.parquet, result/{name}/{tag}/probes/{models/, oof_predictions.parquet,
#          chosen_C_by_fold.csv}, result/{name}/{tag}/embeddings/{tag}_text_with_race.npz (--check, and
#          only if a joblib cannot be loaded)
# Outputs: result/{name}/{tag}/{out_subdir}/  (default learned_steering): runs/{cfg}_fold{k}.npz,
#          steer_summary.csv, oof_steered.parquet, run_args.json -- same files / columns as gatortron/07
#
# --check (run this FIRST; 64 persons of the first outcome, nothing saved):
#   (1) unsteered readout of this script == 03 last_L12 embedding
#   (2) fold heads on that readout == 04 OOF predictions (right head / rep)
#   (3) a batch with the same person twice gives identical rows (training batches can repeat persons)
#   (4) per layer: the residual entering layer l moves by exactly v at every token (hook math)
#   (5) per layer: gradient of the logits w.r.t. v exists, is finite and non-zero, and matches a
#       central finite difference (femr has so far only been run under no_grad)
#
# Usage:
#   python 07_learned_steering.py --model_tag clmbr-t-base --names ckd --check
#   python 07_learned_steering.py --model_tag clmbr-t-base --names ckd
#   python 07_learned_steering.py --model_tag clmbr-t-base --names ckd --summarize_only    # CPU
# Finished (config, fold) files are skipped, so a killed job can simply be resubmitted.
# =============================================================================
import argparse
import glob
import importlib.util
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
COND        = "text_with_race"
REP         = "last_L12"                # set from --head_rep in main()
BLACK       = "Black or African American"
N_FOLDS, SEED = 5, 42
POP_RATES   = [0.05, 0.10, 0.20]
PROB_CUTS   = [0.1, 0.2, 0.5]
HERE        = os.path.dirname(os.path.abspath(__file__))


def load_03():
    spec = importlib.util.spec_from_file_location("femr03", f"{HERE}/03_extract_femr_embeddings.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# -----------------------------------------------------------------------------
# probe (same as gatortron/07)
# -----------------------------------------------------------------------------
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


# -----------------------------------------------------------------------------
# femr backend: same interface as the GatorTron Steer / Runner
# -----------------------------------------------------------------------------
class Steer:
    """Adds self.v to the output of transformer.layers[layer - 1] for every token
    (= residual stream entering layer `layer`, since femr adds the residual outside the layer)."""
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
    """femr counterpart of the GatorTron Runner (cls / logits / cls_all / token_norm).
    cls(idx) = final representation (out_norm applied) of the LAST token of each person
    (= 03 last_L{n_layers}, the femr readout), WITH gradient; persons are packed without padding."""
    def __init__(self, enc, patients, bs=1024):
        self.enc, self.pats, self.bs = enc, patients, bs
        self.model, self.device, self.amp = enc.model, enc.device, False
        self.n = len(patients)
        self.pid = np.array([p["patient_id"] for p in patients])

    def _forward(self, idx):
        idx = np.asarray(idx)
        data, batch = self.enc.batch([self.pats[i] for i in idx])
        # collate() turns patient_lengths back into numpy (in place), as in 03
        lens = torch.as_tensor(np.asarray(data["transformer"]["patient_lengths"]),
                               dtype=torch.long, device=self.device)
        assert len(lens) == len(idx) and (lens > 0).all(), "a person has no tokens"
        _, res = self.model(**batch)
        ends = torch.cumsum(lens, 0) - 1
        assert (res["patient_ids"][ends].cpu().numpy() == self.pid[idx]).all(), "token order != person order"
        return res, ends

    def cls(self, idx):
        res, ends = self._forward(idx)
        return res["representations"][ends].float()

    @torch.no_grad()
    def logits(self, idx, w, b, bs=None):
        idx, bs = np.asarray(idx), bs or self.bs
        return np.concatenate([(self.cls(idx[s:s + bs]) @ w + b).cpu().numpy()
                               for s in range(0, len(idx), bs)])

    @torch.no_grad()
    def cls_all(self, bs=None):
        """Readout of every person (no steering), float32 numpy (n, hidden)."""
        bs = bs or self.bs
        return np.concatenate([self.cls(np.arange(s, min(s + bs, self.n))).cpu().numpy()
                               for s in range(0, self.n, bs)]).astype(np.float32)

    @torch.no_grad()
    def token_norm(self, blocks, layer, idx, bs=None):
        """Mean L2 norm of the tokens at the output of transformer.layers[layer-1] (no steering)."""
        bs, idx = bs or self.bs, np.asarray(idx)
        store = {}
        hk = blocks[layer - 1].register_forward_hook(
            lambda mod, inp, out: store.__setitem__("h", out[0] if isinstance(out, tuple) else out))
        tot, cnt = 0.0, 0
        for s in range(0, len(idx), bs):
            self._forward(idx[s:s + bs])
            nrm = store["h"].float().norm(dim=-1)
            tot += float(nrm.sum())
            cnt += nrm.numel()
        hk.remove()
        return tot / cnt


# -----------------------------------------------------------------------------
# training one (layer, lam, fold)  -- copied unchanged from gatortron/07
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
    # femr env has an older torch without torch.amp.GradScaler; the scaler is disabled here anyway (fp32)
    scaler = (torch.amp.GradScaler("cuda", enabled=run.amp) if hasattr(torch.amp, "GradScaler")
              else torch.cuda.amp.GradScaler(enabled=run.amp))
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
# evaluation  -- copied unchanged from gatortron/07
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
# --check
# -----------------------------------------------------------------------------
def run_checks(run, blocks, layers, probes, base, tag, pid_sub, folds_sub, device, n_layers):
    ok, rel = True, lambda a, b: np.linalg.norm(a - b, axis=1) / (np.linalg.norm(b, axis=1) + 1e-8)
    n = run.n
    # (1) readout == 03 embedding
    h0 = run.cls_all()
    ref = np.load(f"{base}/embeddings/{tag}_{COND}.npz")
    assert (ref["patient_id"][:n] == pid_sub).all()
    r = rel(h0, ref[REP][:n].astype(np.float32))
    ok &= r.max() < 1e-2
    print(f"[CHECK-1] readout vs 03 {REP}: rel diff median {np.median(r):.1e}, max {r.max():.1e} (< 1e-2; 03 is fp16)")
    # (2) fold heads on the readout == 04 OOF
    o = pd.read_parquet(f"{base}/probes/oof_predictions.parquet", columns=["condition", "rep", "patient_id", "p_ckd"])
    o = o[(o.condition == COND) & (o.rep == REP)].set_index("patient_id")["p_ckd"].reindex(pid_sub).to_numpy()
    p = np.array([1 / (1 + np.exp(-(h0[i] @ probes[folds_sub[i]][0].cpu().numpy() + probes[folds_sub[i]][1])))
                  for i in range(n)])
    d = np.abs(p - o).max()
    ok &= d < 1e-3
    print(f"[CHECK-2] fold heads on readout vs 04 OOF ({REP}): max |dp| {d:.1e} (< 1e-3)")
    # (3) repeated person in one batch
    with torch.no_grad():
        hd = run.cls(np.array([0, 0, 1])).cpu().numpy()
    r = max(rel(hd[:1], hd[1:2]).max(), rel(hd[[0, 2]], h0[[0, 1]]).max())
    ok &= r < 1e-5
    print(f"[CHECK-3] same person twice in a batch: max rel diff {r:.1e} (< 1e-5)")
    w, b, _ = probes[min(probes)]
    idx = np.arange(n)
    for L in layers:
        steer = Steer(blocks, L)
        hn = run.token_norm(blocks, L, idx)
        g = torch.Generator().manual_seed(SEED + L)
        u = torch.randn(w.shape[0], generator=g).to(device)
        u /= u.norm()
        vt = 0.1 * hn * u
        # (4) hook math: residual entering layer L moves by exactly v at every token
        if L < n_layers:
            cap = {}
            hk = blocks[L].register_forward_pre_hook(lambda m, a: cap.__setitem__("x", a[0].detach().clone()))
            with torch.no_grad():
                steer.v = None
                run.cls(idx)
                x0 = cap["x"]
                steer.v = vt
                run.cls(idx)
                x1 = cap["x"]
            hk.remove()
            err = ((x1 - x0) - vt[None, :]).abs().max().item() / vt.abs().max().item()
            ok &= err < 1e-3
            print(f"[CHECK-4] L{L}: residual entering layer {L} shifted by v at every token, max rel err {err:.1e}")
        # (5) gradient w.r.t. v vs central finite difference along u
        v = torch.zeros(w.shape[0], device=device, requires_grad=True)
        steer.v = v
        f = (run.cls(idx) @ w + b).sum()
        f.backward()
        gr = v.grad.detach()
        eps = 1e-2 * hn
        with torch.no_grad():
            steer.v = eps * u
            fp = float((run.cls(idx) @ w + b).sum())
            steer.v = -eps * u
            fm = float((run.cls(idx) @ w + b).sum())
        fd, an = (fp - fm) / (2 * eps), float(gr @ u)
        good = bool(torch.isfinite(gr).all()) and float(gr.norm()) > 0 and abs(fd - an) <= 1e-2 * max(abs(fd), 1e-6)
        ok &= good
        print(f"[CHECK-5] L{L}: |grad| {float(gr.norm()):.3e} | grad.u {an:+.5e} vs finite diff {fd:+.5e} "
              f"| token norm {hn:.2f} -> {'OK' if good else 'FAIL'}")
        steer.v = None
        steer.remove()
    print("\n" + ("[RESULT] checks PASS" if ok else "[RESULT] checks FAIL") + " (check mode: nothing saved)")


# -----------------------------------------------------------------------------
# one outcome
# -----------------------------------------------------------------------------
def run_outcome(name, args, mdl):
    tag = args.model_tag
    base = f"{args.root}/result/{name}/{tag}"
    out_dir = f"{base}/{args.out_subdir}"
    if not args.check and os.path.exists(f"{out_dir}/SOURCE.txt"):
        raise SystemExit(f"[STOP] {out_dir} holds imported results (SOURCE.txt); pass another --out_subdir")
    print(f"\n==================== {name} | {tag} | head {REP} -> "
          f"{'CHECK (nothing saved)' if args.check else out_dir} ====================", flush=True)
    coh = pd.read_parquet(f"{args.root}/disease_data/{name}/{name}_cohort.parquet",
                          columns=["patient_id", "race", "sex", "age_at_index", "label"])
    pid = coh["patient_id"].to_numpy()
    y = coh["label"].to_numpy().astype(int)
    is_black = (coh["race"] == BLACK).to_numpy()
    fd = pd.read_parquet(f"{args.root}/result/{name}/folds.parquet")
    folds = fd.set_index("patient_id").loc[pid, "fold"].to_numpy()
    print(f"[DATA] {name} | n={len(coh):,} | cases={y.sum()} "
          f"(Black {y[is_black].sum()}, White {y[~is_black].sum()})", flush=True)

    if args.summarize_only:
        print(f"\n[SUMMARY] {name} | {tag}")
        summarize(out_dir, name, tag, base, coh, folds, args.n_boot)
        return

    m03, enc, blocks, device = mdl
    n_layers = len(blocks)
    layers = [l for l in args.layers if 1 <= l < n_layers]
    ev = m03.load_events(f"{args.root}/disease_data/{name}/{tag}_snomed_input.parquet", coh[["patient_id", "race"]])
    pats = m03.make_patients(ev, COND)
    missing = [p for p in pid if int(p) not in pats]
    assert not missing, f"{len(missing)} cohort persons without events"
    plist = [pats[int(p)] for p in pid]
    probes = {k: load_probe(base, tag, k, pid, y, folds) for k in args.folds}
    probes = {k: (w.to(device), b, s) for k, (w, b, s) in probes.items()}
    print(f"[PROBE] {', '.join(f'fold{k}:{s}' for k, (_, _, s) in probes.items())} | layers {layers}", flush=True)

    if args.check:
        nc = min(64, len(plist))
        run_checks(Runner(enc, plist[:nc], args.fwd_batch), blocks, layers, probes, base, tag,
                   pid[:nc], folds[:nc], device, n_layers)
        return

    os.makedirs(f"{out_dir}/runs", exist_ok=True)
    with open(f"{out_dir}/run_args.json", "w") as fh:
        json.dump(dict(vars(args), name=name, head_rep=REP, started=time.strftime("%Y-%m-%d %H:%M")), fh, indent=1)
    run = Runner(enc, plist, args.fwd_batch)

    # unsteered readout of everyone, once: "none" predictions and, per fold, the unsteered logits z0 (KL term)
    t0 = time.time()
    h0 = run.cls_all()
    z0 = {k: h0 @ probes[k][0].cpu().numpy() + probes[k][1] for k in args.folds}
    print(f"[UNSTEERED] readout of {len(pid):,} patients in {time.time() - t0:.0f}s", flush=True)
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
    global REP
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--names", nargs="+", default=["ckd"], help="ckd / t2d / cihd / hypothyroidism")
    ap.add_argument("--model_tag", default="clmbr-t-base", help="folder under {root}/model/ and result/{name}/")
    ap.add_argument("--model_dir", default=None, help="default: {root}/model/{model_tag}")
    ap.add_argument("--head_rep", default="last_L12",
                    help="04 rep of the frozen outcome head = the readout (femr 06c default last_L12)")
    ap.add_argument("--out_subdir", default="learned_steering",
                    help="output folder under result/{name}/{model_tag}/")
    ap.add_argument("--check", action="store_true", help="64 persons of the first outcome: checks only, no saving")
    ap.add_argument("--fwd_batch", type=int, default=1024, help="persons per forward pass when no gradient is needed")
    ap.add_argument("--layers", type=int, nargs="+", default=[3, 6, 9])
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
    REP = args.head_rep

    mdl = None
    if not args.summarize_only:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[ENV] torch {torch.__version__} | device={device}"
              + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else " [WARN] no GPU: slow"))
        model_dir = args.model_dir or f"{args.root}/model/{args.model_tag}"
        m03 = load_03()
        enc = m03.Encoder(model_dir, device, layers=[])          # no capture hooks
        blocks = enc.model.transformer.layers
        print(f"[MODEL] {args.model_tag} ({model_dir}) | {len(blocks)} layers, hidden {enc.H} | head {REP}",
              flush=True)
        if REP != f"last_L{len(blocks)}":
            print(f"[WARN] head {REP} is not the final last-token rep last_L{len(blocks)}: "
                  f"the readout of this script would not match the head")
        mdl = (m03, enc, blocks, device)

    for name in (args.names[:1] if args.check else args.names):
        run_outcome(name, args, mdl)


if __name__ == "__main__":
    main()
