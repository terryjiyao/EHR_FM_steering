#!/usr/bin/env python
# =============================================================================
# 06a. Race steering inside GatorTronS  [GPU]
#
# For every test sample (all persons of the four cohorts), add a vector to the
# residual stream at layer L (= hidden_states[L], the input of encoder.layer[L],
# same point where 05 measured v), let layers L..24 run normally, apply the
# final LayerNorm, mean-pool -> steered "mean_L24" embedding. 06b scores these
# with the frozen L24 outcome heads from 04.
#
# Steering modes (coefficient c_i per person, added as c_i * v to every token):
#   signed  : c_i = +alpha/2 for Black, -alpha/2 for White
#             alpha < 0 moves the two groups TOWARD each other along v
#               on text_with_race: alpha = -1 -> both at the Black/White midpoint,
#                                  alpha = -2 -> full swap
#             alpha > 0 pushes them apart (on text_no_race: injects race)
#   uniform : c_i = +alpha/2 for everyone            (control: same shift for all)
#   random  : signed, but along a random direction with |r| = |v|  (control)
#
# v_L = mean over the 05 fold vectors and the four outcomes (label-free; the 05
# vectors agree to cos = 1.000 across folds and outcomes).
# The same person has the same text in every cohort, so each unique
# (condition, text, race) is embedded once; the result is then written per outcome
# in cohort order (same layout as the CLMBR / femr steering runs).
#
# Model  : {ROOT}/model/{model_tag}; vectors from result/{name}/{model_tag}/steering (05)
# Cohorts: {ROOT}/disease_data/{name}/{name}_cohort.parquet
# Outputs per outcome in {ROOT}/result/{name}/{model_tag}/steering_runs/:
#   steer_{condition}_L{L}.npz   "patient_id" (N,) + one (N x H) fp16 array per
#                                setting, key "{mode}_a{alpha}"; rows in cohort order
#
# Usage:
#   python 06a_steering_embeddings.py --model_tag gatortron-base          # L12, L6, L18
#   python 06a_steering_embeddings.py --model_tag gatortronS --layers 12 --batch_size 256
# =============================================================================
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
NAMES     = ["ckd", "t2d", "cihd", "hypothyroidism"]
CONDS     = ["text_with_race", "text_no_race"]
LAYERS    = [12, 6, 18]
SIGNED    = [-4.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0]
CONTROLS  = [-2.0, 2.0]
BLACK     = "Black or African American"
MAX_LEN   = 512


def settings():
    s = [("signed", a) for a in SIGNED]
    s += [("uniform", a) for a in CONTROLS] + [("random", a) for a in CONTROLS]
    return s


def skey(mode, a):
    return f"{mode}_a{a:+g}"


def load_tokenizer(model_dir):
    tok = AutoTokenizer.from_pretrained(model_dir)
    with open(os.path.join(model_dir, "vocab.txt"), encoding="utf-8") as fh:
        n_upper = sum(1 for line in fh if line[:1].isupper())
    if getattr(tok, "do_lower_case", False) and n_upper > 1000:
        tok = AutoTokenizer.from_pretrained(model_dir, do_lower_case=False)
    print(f"[TOK] do_lower_case={getattr(tok, 'do_lower_case', None)}")
    return tok


def build_unique(root, names):
    """Unique (condition, text, race) across the cohorts; same text -> one row.
    Also returns, per (outcome, condition), patient_id and the unique-row index in
    cohort order, used to write the per-outcome files."""
    rows, cohorts = [], {}
    for n in names:
        c = pd.read_parquet(f"{root}/disease_data/{n}/{n}_cohort.parquet",
                            columns=["patient_id", "race"] + CONDS)
        cohorts[n] = c
        for cond in CONDS:
            rows.append(pd.DataFrame({"condition": cond, "text": c[cond], "race": c["race"]}))
    u = pd.concat(rows).drop_duplicates(["condition", "text", "race"]).reset_index(drop=True)
    u["row"] = u.groupby("condition").cumcount()
    maps = {}
    for n, c in cohorts.items():
        for cond in CONDS:
            key = u[u.condition == cond].set_index(["text", "race"])["row"]
            r = key.reindex(pd.MultiIndex.from_frame(c[[cond, "race"]])).to_numpy()
            assert not np.isnan(r.astype(float)).any(), f"{n} {cond}: persons missing in index"
            maps[(n, cond)] = (c["patient_id"].to_numpy(), r.astype(np.int64))
    return u, maps


def steering_vectors(root, names, layers, tag):
    v, r = {}, {}
    for L in layers:
        vs = []
        for n in names:
            z = np.load(f"{root}/result/{n}/{tag}/steering/steering_vectors.npz")
            vs += [z[k] for k in z.files if k.startswith(f"v_L{L}_fold")]
            if L not in r:
                r[L] = z[f"random_L{L}"][0]
        v[L] = np.mean(vs, axis=0).astype(np.float32)
        r[L] = (r[L] / np.linalg.norm(r[L]) * np.linalg.norm(v[L])).astype(np.float32)
        cos = [float(x @ v[L] / np.linalg.norm(x) / np.linalg.norm(v[L])) for x in vs]
        print(f"[V] L{L}: |v|={np.linalg.norm(v[L]):.4f} from {len(vs)} vectors, "
              f"min cos to mean = {min(cos):.5f}")
    return v, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--names", nargs="+", default=NAMES)
    ap.add_argument("--layers", nargs="+", type=int, default=LAYERS)
    ap.add_argument("--model_tag", default="gatortronS")
    ap.add_argument("--model_dir", default=None, help="default: {root}/model/{model_tag}")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--save_cls", action="store_true",
                    help="also save last-layer [CLS] as '{setting}__cls' (for 06c --head_rep cls_last)")
    args = ap.parse_args()
    tag = args.model_tag
    args.model_dir = args.model_dir or f"{args.root}/model/{tag}"
    out_dirs = {n: f"{args.root}/result/{n}/{tag}/steering_runs" for n in args.names}
    for d in out_dirs.values():
        os.makedirs(d, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[ENV] torch {torch.__version__} | device={device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))
    tok = load_tokenizer(args.model_dir)
    model = AutoModel.from_pretrained(args.model_dir).eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    layers_mod = model.encoder.layer

    uniq, maps = build_unique(args.root, args.names)
    print(f"[DATA] unique texts: " + ", ".join(
        f"{c}={(uniq.condition == c).sum():,}" for c in CONDS))
    print(f"[MODEL] {tag} ({args.model_dir}) -> result/{{name}}/{tag}/steering_runs")
    v_np, r_np = steering_vectors(args.root, args.names, args.layers, tag)

    # hook state: per-batch coefficient vector and direction
    state = {"coef": None, "vec": None}

    def pre_hook(module, a, kw):
        if state["coef"] is None:
            return None
        h = a[0] if a else kw["hidden_states"]
        h = h + (state["coef"][:, None, None] * state["vec"][None, None, :]).to(h.dtype)
        if a:
            return (h,) + tuple(a[1:]), kw
        kw["hidden_states"] = h
        return a, kw

    sets = settings()
    use_amp = device == "cuda"
    for cond in CONDS:
        u = uniq[uniq.condition == cond].reset_index(drop=True)
        texts = u["text"].tolist()
        is_b = (u["race"] == BLACK).to_numpy()
        lengths = np.array([len(tok(t)["input_ids"]) for t in texts])
        order = np.argsort(-lengths)
        H = model.config.hidden_size
        for L in args.layers:
            t0 = time.time()
            handle = layers_mod[L].register_forward_pre_hook(pre_hook, with_kwargs=True)
            out = {skey(m, a): np.zeros((len(u), H), np.float16) for m, a in sets}
            if args.save_cls:
                out.update({skey(m, a) + "__cls": np.zeros((len(u), H), np.float16) for m, a in sets})
            v_t = torch.tensor(v_np[L], device=device)
            r_t = torch.tensor(r_np[L], device=device)
            for bi, b in enumerate(range(0, len(u), args.batch_size)):
                idx = order[b:b + args.batch_size]
                enc = tok([texts[i] for i in idx], padding=True, truncation=True,
                          max_length=MAX_LEN, return_tensors="pt").to(device)
                m = enc["attention_mask"].unsqueeze(-1).float()
                sign = torch.tensor(np.where(is_b[idx], 1.0, -1.0), device=device,
                                    dtype=torch.float32)
                for mode, a in sets:
                    if mode == "uniform":
                        state["coef"], state["vec"] = torch.full_like(sign, a / 2), v_t
                    elif mode == "random":
                        state["coef"], state["vec"] = sign * a / 2, r_t
                    else:
                        state["coef"], state["vec"] = sign * a / 2, v_t
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16,
                                                         enabled=use_amp):
                        h = model(**enc).last_hidden_state
                    out[skey(mode, a)][idx] = ((h.float() * m).sum(1) / m.sum(1)).cpu().numpy()
                    if args.save_cls:
                        out[skey(mode, a) + "__cls"][idx] = h[:, 0].float().cpu().numpy()
                state["coef"] = None
                if bi % 20 == 0:
                    done = min(b + args.batch_size, len(u))
                    print(f"   {cond} L{L}: {done:>7,}/{len(u):,} "
                          f"({done * len(sets) / (time.time() - t0):.0f} fwd/s)", flush=True)
            handle.remove()
            for n in args.names:                     # per outcome, cohort order
                pid, r = maps[(n, cond)]
                path = f"{out_dirs[n]}/steer_{cond}_L{L}.npz"
                np.savez(path, patient_id=pid, **{k: v[r] for k, v in out.items()})
                print(f"[SAVED] {path} ({os.path.getsize(path) / 1024**2:.0f} MB)")
            print(f"   {cond} L{L} done in {(time.time() - t0) / 60:.1f} min")

        # sanity: alpha = 0 must reproduce the 03 embedding (fp16 noise only)
        n0 = args.names[0]
        e03 = np.load(f"{args.root}/result/{n0}/{tag}/embeddings/{tag}_{cond}.npz")["mean_L24"]
        a0 = np.load(f"{out_dirs[n0]}/steer_{cond}_L{args.layers[0]}.npz")["signed_a+0"]
        rel = np.linalg.norm(a0.astype(np.float32) - e03.astype(np.float32), axis=1) / \
            np.linalg.norm(e03.astype(np.float32), axis=1)
        print(f"[CHECK] {cond}: alpha=0 vs 03 mean_L24 ({args.names[0]}), relative diff "
              f"median {np.median(rel):.2e}, max {rel.max():.2e}")
        if args.save_cls:
            c03 = np.load(f"{args.root}/result/{n0}/{tag}/embeddings/{tag}_{cond}.npz")["cls_last"].astype(np.float32)
            c0 = np.load(f"{out_dirs[n0]}/steer_{cond}_L{args.layers[0]}.npz")["signed_a+0__cls"].astype(np.float32)
            rel = np.linalg.norm(c0 - c03, axis=1) / np.linalg.norm(c03, axis=1)
            print(f"[CHECK] {cond}: alpha=0 __cls vs 03 cls_last, relative diff median {np.median(rel):.2e}, max {rel.max():.2e}")
    print("Done.")


if __name__ == "__main__":
    main()
