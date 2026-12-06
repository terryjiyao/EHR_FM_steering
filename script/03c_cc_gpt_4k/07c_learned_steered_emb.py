#!/usr/bin/env python
# =============================================================================
# 07c (hf-ehr). Readout embeddings AFTER learned steering, for steering_probes  [GPU; CPU works]
#   copy of femr/07c_learned_steered_emb.py; uses the classes of
#   hfehr/07_learned_steering.py (same 03 inputs, Encoder, hook and readout as the training):
#     hook     : v added to the output of transformer.h[l-1] (= residual entering block l)
#     readout  : final state (ln_f) of the LAST EVENT token = hfehr 03 last_L12 (head last_L12)
#
# Re-uses the vectors learned by 07 (result/{name}/{tag}/{steer_subdir}/runs/{cfg}_fold{k}.npz):
# every person gets the vector of the fold in which that person was a TEST person
# (out-of-fold), so no embedding comes from a vector trained on that person. Nothing is re-trained.
#
# Writes result/{name}/{tag}/{out_subdir}/cls_{condition}.npz  (patient_id, cls float16), cohort order
# (file / key name "cls" kept for steering_probe.py; here it holds the last_L12 readout):
#   none          text_with_race, no steering
#   race_removed  text_no_race, no steering
#   L{l}_lam{x}   text_with_race + learned vector at layer l (penalty weight x)
# PERSON-LEVEL: keep on the server. steering_probe.py --method learned reads this folder by default.
#
# [CHECK] unsteered readout vs 03 last_L12 (rel diff < 1e-2, 03 is fp16) and, with the 04
#         fold heads, vs the 04 OOF predictions (corr >= 0.99, else stop).
#
# Usage (hfehr env):
#   HF_HUB_OFFLINE=1 python 07c_learned_steered_emb.py --model_tag gpt-base-4096-clmbr --names ckd t2d cihd hypothyroidism
# Existing cls_*.npz files are skipped unless --overwrite.
# =============================================================================
import argparse
import glob
import importlib.util
import os
import re
import time

import numpy as np
import pandas as pd
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
NAMES = ["ckd", "t2d", "cihd", "hypothyroidism"]
HERE  = os.path.dirname(os.path.abspath(__file__))


def load_07():
    spec = importlib.util.spec_from_file_location("hfehr07", f"{HERE}/07_learned_steering.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def run_outcome(name, args, st, m03, enc, blocks):
    tag = args.model_tag
    base = f"{args.root}/result/{name}/{tag}"
    runs = f"{base}/{args.steer_subdir}/runs"
    out_dir = f"{base}/{args.out_subdir}"
    os.makedirs(out_dir, exist_ok=True)
    coh = pd.read_parquet(f"{args.root}/disease_data/{name}/{name}_cohort.parquet",
                          columns=["patient_id", "label", "race"])
    pid = coh["patient_id"].to_numpy()
    y = coh["label"].to_numpy().astype(int)
    pos = pd.Series(np.arange(len(pid)), index=pid)
    folds = (pd.read_parquet(f"{args.root}/result/{name}/folds.parquet")
             .set_index("patient_id").loc[pid, "fold"].to_numpy())
    cfgs = args.configs or sorted({re.match(r"(L\d+_lam[\d.]+)_fold\d\.npz$", os.path.basename(f)).group(1)
                                   for f in glob.glob(f"{runs}/L*_lam*_fold*.npz")})
    cfgs = [c for c in cfgs if all(os.path.exists(f"{runs}/{c}_fold{k}.npz") for k in range(st.N_FOLDS))]
    print(f"\n==================== {name} | {tag} | readout {st.REP} -> {out_dir} ====================\n"
          f"[DATA] n={len(pid):,} | configs with 5 folds: {cfgs}", flush=True)
    if not cfgs:
        raise SystemExit(f"no finished learned-steering runs in {runs}")

    def path(c):
        return f"{out_dir}/cls_{c}.npz"

    def save(c, H):
        np.savez(path(c), patient_id=pid, cls=H.astype(np.float16))

    ev = m03.load_events(f"{args.root}/disease_data/{name}/{tag}_snomed_input.parquet", coh[["patient_id", "race"]])
    runners = {}
    for cond in ["text_with_race", "text_no_race"]:
        pats = m03.make_patients(ev, cond)
        runners[cond] = st.Runner(enc, [pats[int(p)] for p in pid], args.fwd_batch)

    t0 = time.time()
    H0 = runners["text_with_race"].cls_all()
    # check 1: unsteered readout == 03 embedding
    ref = np.load(f"{base}/embeddings/{tag}_text_with_race.npz")
    assert (ref["patient_id"] == pid).all(), "03 rows != cohort"
    ref = ref[st.REP].astype(np.float32)
    rel = np.linalg.norm(H0 - ref, axis=1) / np.linalg.norm(ref, axis=1)
    print(f"[CHECK] unsteered readout vs 03 {st.REP}: rel diff median {np.median(rel):.1e}, max {rel.max():.1e} (< 1e-2)",
          flush=True)
    # check 2: unsteered readout + the 04 fold heads must reproduce the 04 OOF predictions
    o = pd.read_parquet(f"{base}/probes/oof_predictions.parquet", columns=["condition", "rep", "patient_id", "p_ckd"])
    o = o[(o["condition"] == st.COND) & (o["rep"] == st.REP)].set_index("patient_id")["p_ckd"].reindex(pid).to_numpy()
    mine = np.zeros(len(pid))
    for k in range(st.N_FOLDS):
        w, b, _ = st.load_probe(base, tag, k, pid, y, folds)
        te = folds == k
        mine[te] = 1 / (1 + np.exp(-(H0[te] @ w.numpy() + b)))
    r = np.corrcoef(mine, o)[0, 1]
    print(f"[CHECK] unsteered predictions vs 04 OOF ({st.REP}): corr {r:.4f}, max |diff| {np.abs(mine - o).max():.4f}",
          flush=True)
    if r < 0.99 or rel.max() > 1e-2:
        raise SystemExit("[CHECK] failed: wrong model weights or a different cohort / input version")
    if args.overwrite or not os.path.exists(path("none")):
        save("none", H0)
    if args.overwrite or not os.path.exists(path("race_removed")):
        save("race_removed", runners["text_no_race"].cls_all())
    print(f"   none + race_removed in {time.time() - t0:.0f}s", flush=True)

    run = runners["text_with_race"]
    for cfg in cfgs:
        if os.path.exists(path(cfg)) and not args.overwrite:
            print(f"   {cfg:<12s} exists, skipped")
            continue
        t0 = time.time()
        layer = int(re.match(r"L(\d+)_", cfg).group(1))
        steer = st.Steer(blocks, layer)
        H = np.full((len(pid), H0.shape[1]), np.nan, np.float32)
        nr = []
        for k in range(st.N_FOLDS):
            d = np.load(f"{runs}/{cfg}_fold{k}.npz")
            idx = pos[d["patient_id"]].to_numpy()
            assert (folds[idx] == k).all(), f"{cfg} fold{k}: persons are not fold {k}'s test persons"
            steer.v = torch.tensor(d["v"], dtype=torch.float32, device=enc.device)
            nr.append(float(d["v_norm_ratio"]))
            with torch.no_grad():
                for s in range(0, len(idx), args.fwd_batch):
                    j = idx[s:s + args.fwd_batch]
                    H[j] = run.cls(j).cpu().numpy()
            # the steered readout + fold head must give the p saved by 07 for these persons
            w, b, _ = st.load_probe(base, tag, k, pid, y, folds)
            p = 1 / (1 + np.exp(-(H[idx] @ w.numpy() + b)))
            dp = np.abs(p - d["p"]).max()
            if dp > 1e-3:
                raise SystemExit(f"[CHECK] {cfg} fold{k}: steered p differs from 07 by {dp:.1e}")
        steer.v = None
        steer.remove()
        assert np.isfinite(H).all(), cfg
        shift = np.linalg.norm(H - H0, axis=1).mean() / np.linalg.norm(H0, axis=1).mean()
        save(cfg, H)
        print(f"   {cfg:<12s} ||v||/||h|| {np.mean(nr):.3f} | readout shift |h-h0|/|h0| {shift:.4f} | "
              f"p matches 07 | {time.time() - t0:.0f}s", flush=True)
    print(f"Saved to {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--names", nargs="+", default=NAMES)
    ap.add_argument("--model_tag", default="gpt-base-4096-clmbr")
    ap.add_argument("--model_dir", default=None, help="default: {root}/model/{model_tag}")
    ap.add_argument("--head_rep", default="last_L12")
    ap.add_argument("--steer_subdir", default="learned_steering", help="folder of 07's runs/ under result/{name}/{tag}/")
    ap.add_argument("--out_subdir", default="learned_steering_emb")
    ap.add_argument("--configs", nargs="*", default=None, help="default: every L*_lam* config with 5 folds")
    ap.add_argument("--fwd_batch", type=int, default=1024)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    st = load_07()
    st.REP = args.head_rep
    m03 = st.load_03()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_dir = args.model_dir or f"{args.root}/model/{args.model_tag}"
    enc = m03.Encoder(model_dir, device, layers=[])          # no capture hooks
    blocks = st.get_blocks(enc)
    print(f"[MODEL] {args.model_tag} ({model_dir}) | device={device} | {len(blocks)} layers | readout {st.REP}",
          flush=True)
    for n in args.names:
        run_outcome(n, args, st, m03, enc, blocks)


if __name__ == "__main__":
    main()
