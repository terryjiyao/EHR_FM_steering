#!/usr/bin/env python
# =============================================================================
# 07c. Final-layer [CLS] embeddings AFTER learned steering, for the SDOH / race probes  [GPU]
#      Port of Ruofan's steered_embeddings.py to the CAA layout; uses the classes of
#      07_learned_steering.py (same tokenizer, hook and readout as the training).
#
# Re-uses the vectors learned by 07 (result/{name}/{tag}/{steer_subdir}/runs/{cfg}_fold{k}.npz):
# every patient gets the vector of the fold in which that patient was a TEST patient
# (out-of-fold), so no patient's embedding comes from a vector trained on them. Nothing is re-trained.
#
# Writes result/{name}/{tag}/{out_subdir}/cls_{condition}.npz  (patient_id, cls float16), cohort order:
#   none          text_with_race, no steering
#   race_removed  text_no_race, no steering
#   L{l}_lam{x}   text_with_race + learned vector at layer l (penalty weight x)
# PERSON-LEVEL: keep on the server. 02_probe_sdoh.py --method learned reads this folder by default.
#
# [CHECK] unsteered readout + the 04 cls_last fold heads must reproduce the 04 OOF predictions
#         (corr >= 0.99, else stop: wrong model or data version).
#
# Usage (GPU, ~20 s per configuration):
#   python 07c_learned_steered_emb.py --model_tag gatortronS --names ckd t2d cihd hypothyroidism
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
    spec = importlib.util.spec_from_file_location("g07", f"{HERE}/07_learned_steering.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def run_outcome(name, args, st, tok, model, blocks, device, amp):
    tag = args.model_tag
    base = f"{args.root}/result/{name}/{tag}"
    runs = f"{base}/{args.steer_subdir}/runs"
    out_dir = f"{base}/{args.out_subdir}"
    os.makedirs(out_dir, exist_ok=True)
    coh = pd.read_parquet(f"{args.root}/disease_data/{name}/{name}_cohort.parquet",
                          columns=["patient_id", "label", "text_with_race", "text_no_race"])
    pid = coh["patient_id"].to_numpy()
    y = coh["label"].to_numpy().astype(int)
    pos = pd.Series(np.arange(len(pid)), index=pid)
    folds = pd.read_parquet(f"{args.root}/result/{name}/folds.parquet").set_index("patient_id").loc[pid, "fold"].to_numpy()
    cfgs = args.configs or sorted({re.match(r"(L\d+_lam[\d.]+)_fold\d\.npz$", os.path.basename(f)).group(1)
                                   for f in glob.glob(f"{runs}/L*_lam*_fold*.npz")})
    cfgs = [c for c in cfgs if all(os.path.exists(f"{runs}/{c}_fold{k}.npz") for k in range(st.N_FOLDS))]
    print(f"\n==================== {name} | {tag} -> {out_dir} ====================\n"
          f"[DATA] n={len(pid):,} | configs with 5 folds: {cfgs}", flush=True)
    if not cfgs:
        raise SystemExit(f"no finished learned-steering runs in {runs}")

    def path(c):
        return f"{out_dir}/cls_{c}.npz"

    def save(c, H):
        np.savez(path(c), patient_id=pid, cls=H.astype(np.float16))

    runners = {}
    for col in ["text_with_race", "text_no_race"]:
        ids = tok(coh[col].tolist(), truncation=True, max_length=st.MAX_LEN)["input_ids"]
        runners[col] = st.Runner(model, ids, tok.pad_token_id or 0, device, amp)

    t0 = time.time()
    H0 = runners["text_with_race"].cls_all()
    # check: unsteered [CLS] + the 04 fold heads must reproduce the 04 OOF predictions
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
    if r < 0.99:
        raise SystemExit("[CHECK] failed: wrong model weights or a different cohort/text version")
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
        H = None
        for k in range(st.N_FOLDS):
            d = np.load(f"{runs}/{cfg}_fold{k}.npz")
            idx = pos[d["patient_id"]].to_numpy()
            assert (folds[idx] == k).all(), f"{cfg} fold{k}: patients are not fold {k}'s test patients"
            steer.v = torch.tensor(d["v"], dtype=torch.float32, device=device)
            order = idx[np.argsort(-run.lens[idx])]
            with torch.no_grad():
                for s in range(0, len(order), 128):
                    j = order[s:s + 128]
                    h = run.cls(j).cpu().numpy()
                    if H is None:
                        H = np.zeros((len(pid), h.shape[1]), np.float32)
                    H[j] = h
        steer.v = None
        steer.remove()
        save(cfg, H)
        print(f"   {cfg:<12s} {time.time() - t0:.0f}s", flush=True)
    print(f"Saved to {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--names", nargs="+", default=NAMES)
    ap.add_argument("--model_tag", default="gatortronS")
    ap.add_argument("--model_dir", default=None, help="default: {root}/model/{model_tag}")
    ap.add_argument("--steer_subdir", default="learned_steering", help="folder of 07's runs/ under result/{name}/{tag}/")
    ap.add_argument("--out_subdir", default="learned_steering_emb")
    ap.add_argument("--configs", nargs="*", default=None, help="default: every L*_lam* config with 5 folds")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    st = load_07()
    from transformers import AutoModel
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda"
    model_dir = args.model_dir or f"{args.root}/model/{args.model_tag}"
    tok = st.load_tokenizer(model_dir)
    model = AutoModel.from_pretrained(model_dir).eval().to(device)
    for prm in model.parameters():
        prm.requires_grad_(False)
    blocks = st.get_blocks(model)
    print(f"[MODEL] {args.model_tag} ({model_dir}) | device={device} | {len(blocks)} blocks | readout {st.REP}", flush=True)
    for n in args.names:
        run_outcome(n, args, st, tok, model, blocks, device, amp)


if __name__ == "__main__":
    main()
