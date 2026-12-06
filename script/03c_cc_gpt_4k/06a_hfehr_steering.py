#!/usr/bin/env python
# =============================================================================
# 06a (hf-ehr). Race steering inside the Context Clues GPT (gpt-base-4096-clmbr)  [GPU; CPU works]
#   hf-ehr counterpart of femr/06a_femr_steering.py: same modes, alphas, layers, vectors and
#   output files, so 06b / 06c / steering_probe run unchanged (head last_L12).
#
# GPT2 adds the residual INSIDE each block, and hidden_states[L] (= 03 last_L{L}) is the OUTPUT
# of transformer.h[L-1]. A forward hook on h[L-1] adds c * v to that output at every position,
# so the residual stream ENTERING block L moves by exactly c * v (checked with --check); blocks
# L..end and ln_f then run normally and the final state of the LAST EVENT token (= 03 last_L12,
# the position before [EOS]) is saved. Causal model + right padding: padding never affects
# real tokens.
#
# Steering modes (coefficient c_i per person, as in GatorTron / femr 06a):
#   signed  : c_i = +alpha/2 Black, -alpha/2 White    (alpha < 0: groups moved together;
#             on text_with_race alpha = -1 -> both at the midpoint, -2 -> full swap)
#   uniform : c_i = +alpha/2 for everyone            (control)
#   random  : signed, random direction with |r| = |v| (control)
# v_L = mean of the 05 fold vectors over the outcomes (--pool last by default).
#
# Inputs : disease_data/{name}/{name}_cohort.parquet, disease_data/{name}/{tag}_snomed_input.parquet,
#          result/{name}/{tag}/steering(_mean)/steering_vectors.npz (05), result/{name}/{tag}/embeddings (03)
# Output per outcome (rows in cohort order, like 03):
#   {ROOT}/result/{name}/{tag}/steering_runs/steer_{condition}_L{L}.npz
#       one (N x H) float16 array per setting, key "{mode}_a{alpha:+g}"  (= last_L12 readout)
#
# Usage (hfehr env):
#   HF_HUB_OFFLINE=1 python 06a_hfehr_steering.py --check          # 64 persons: hook math + alpha=0 checks
#   HF_HUB_OFFLINE=1 python 06a_hfehr_steering.py --model_tag gpt-base-4096-clmbr
# =============================================================================
import argparse
import importlib.util
import os
import time

import numpy as np
import pandas as pd
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
NAMES    = ["ckd", "t2d", "cihd", "hypothyroidism"]
CONDS    = ["text_with_race", "text_no_race"]
LAYERS   = [6, 3, 9]
SIGNED   = [-4.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0]
CONTROLS = [-2.0, 2.0]
BLACK    = "Black or African American"
HERE     = os.path.dirname(os.path.abspath(__file__))


def load_03():
    spec = importlib.util.spec_from_file_location("hfehr03", f"{HERE}/03_extract_hfehr_embeddings.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def settings():
    return ([("signed", a) for a in SIGNED] + [("uniform", a) for a in CONTROLS]
            + [("random", a) for a in CONTROLS])


def skey(mode, a):
    return f"{mode}_a{a:+g}"


def steering_vectors(root, names, layers, tag, pool):
    sub = "steering" if pool == "last" else f"steering_{pool}"
    v, r = {}, {}
    for L in layers:
        vs = []
        for n in names:
            z = np.load(f"{root}/result/{n}/{tag}/{sub}/steering_vectors.npz")
            vs += [z[k] for k in z.files if k.startswith(f"v_L{L}_fold")]
            if L not in r:
                r[L] = z[f"random_L{L}"][0]
        assert vs, f"no v_L{L} vectors in {sub}/steering_vectors.npz (run 05 first)"
        v[L] = np.mean(vs, axis=0).astype(np.float32)
        r[L] = (r[L] / np.linalg.norm(r[L]) * np.linalg.norm(v[L])).astype(np.float32)
        cos = [float(x @ v[L] / np.linalg.norm(x) / np.linalg.norm(v[L])) for x in vs]
        print(f"[V] L{L}: |v|={np.linalg.norm(v[L]):.4f} from {len(vs)} vectors, "
              f"min cos to mean = {min(cos):.5f}")
    return v, r


class Batcher:
    """Tokenize once (03's Encoder.tokenize), then right-padded batches + last-event positions."""

    def __init__(self, enc, patients):
        self.enc = enc
        self.ids = []
        for s in range(0, len(patients), 2048):
            self.ids += enc.tokenize(patients[s:s + 2048])
        self.last = []
        for x in self.ids:
            ev = [j for j, t in enumerate(x) if t not in enc.special]
            assert ev and x[-1] == enc.eos and ev[-1] == len(x) - 2, "unexpected token layout (see 03 checks)"
            self.last.append(ev[-1])

    def batch(self, idx):
        ids = [self.ids[i] for i in idx]
        L = max(len(x) for x in ids)
        inp = torch.full((len(ids), L), self.enc.pad, dtype=torch.long)
        att = torch.zeros((len(ids), L), dtype=torch.long)
        for i, x in enumerate(ids):
            inp[i, :len(x)] = torch.tensor(x)
            att[i, :len(x)] = 1
        d = self.enc.device
        return inp.to(d), att.to(d), torch.tensor([self.last[i] for i in idx], device=d)


class Steerer:
    """Adds coef_person * vec to the output of transformer.h[L-1] (= residual entering block L)."""

    def __init__(self, enc):
        self.enc, self.coef, self.vec, self.handle = enc, None, None, None
        self.blocks = enc.model.h

    def attach(self, L):
        assert 1 <= L < self.enc.n_layers, f"steering layer must be in 1..{self.enc.n_layers - 1}"
        self.detach()
        self.handle = self.blocks[L - 1].register_forward_hook(self._hook)

    def detach(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None

    def _hook(self, module, inp, out):
        if self.coef is None:
            return None
        h = out[0] if isinstance(out, tuple) else out
        h = h + (self.coef[:, None, None] * self.vec[None, None, :]).to(h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    @torch.no_grad()
    def run(self, bat, is_b, sets, vec_v, vec_r, batch_size):
        """Final last-event-token state for every setting; rows in cohort order."""
        enc, dev = self.enc, self.enc.device
        n, H = len(bat.ids), enc.H
        out = {skey(m, a): np.zeros((n, H), np.float16) for m, a in sets}
        t0 = time.time()
        for bi, b in enumerate(range(0, n, batch_size)):
            idx = np.arange(b, min(b + batch_size, n))
            inp, att, lp = bat.batch(idx)
            r = torch.arange(len(idx), device=dev)
            sign = torch.as_tensor(np.where(is_b[idx], 1.0, -1.0), dtype=torch.float32, device=dev)
            for mode, a in sets:
                self.coef = torch.full_like(sign, a / 2) if mode == "uniform" else sign * a / 2
                self.vec = vec_r if mode == "random" else vec_v
                h = enc.model(input_ids=inp, attention_mask=att).last_hidden_state   # after ln_f
                out[skey(mode, a)][idx] = h[r, lp].float().cpu().numpy()
            self.coef = None
            if bi % 20 == 0:
                done = idx[-1] + 1
                print(f"      {done:>7,}/{n:,} ({done * len(sets) / (time.time() - t0):.0f} "
                      f"person-forwards/s)", flush=True)
        return out


def check_hook(enc, steer, bat, is_b, v, L):
    """Hook math: residual entering block L (= hidden_states[L]) moves by exactly c*v at every real token."""
    idx = np.arange(len(bat.ids))
    inp, att, _ = bat.batch(idx)
    with torch.no_grad():
        steer.coef = None
        x0 = enc.model(input_ids=inp, attention_mask=att, output_hidden_states=True).hidden_states[L]
        c = torch.as_tensor(np.where(is_b[idx], 0.5, -0.5), dtype=torch.float32, device=enc.device)
        steer.coef, steer.vec = c, v
        x1 = enc.model(input_ids=inp, attention_mask=att, output_hidden_states=True).hidden_states[L]
        steer.coef = None
    m = att.bool()
    want = (c[:, None, None] * v[None, None, :]).expand_as(x0)
    err = ((x1 - x0) - want)[m].abs().max().item() / (want.abs().max().item() + 1e-8)
    print(f"[CHECK-HOOK] L{L}: residual entering block {L} shifted by c*v at every token, "
          f"max rel err {err:.1e}")
    return err < 1e-3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--model_tag", default="gpt-base-4096-clmbr")
    ap.add_argument("--model_dir", default=None, help="default: {root}/model/{model_tag}")
    ap.add_argument("--names", nargs="+", default=NAMES)
    ap.add_argument("--layers", nargs="+", type=int, default=LAYERS)
    ap.add_argument("--pool", default="last", choices=["last", "mean"],
                    help="which 05 vectors to use (scored rep is always the final last event token)")
    ap.add_argument("--batch_size", type=int, default=1024, help="persons per batch")
    ap.add_argument("--check", action="store_true", help="64 persons of the first outcome; no saving")
    args = ap.parse_args()
    tag = args.model_tag
    model_dir = args.model_dir or f"{args.root}/model/{tag}"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[ENV] torch {torch.__version__} | device={device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    m03 = load_03()
    enc = m03.Encoder(model_dir, device, layers=[])
    steer = Steerer(enc)
    top = enc.n_layers
    print(f"[MODEL] {tag} | {top} layers, hidden {enc.H} | steering layers {args.layers} | "
          f"scored rep last_L{top}")
    v_np, r_np = steering_vectors(args.root, args.names, args.layers, tag, args.pool)
    sets = settings()

    names = args.names[:1] if args.check else args.names
    ok = True
    for n in names:
        data = f"{args.root}/disease_data/{n}"
        base = f"{args.root}/result/{n}"
        cohort = pd.read_parquet(f"{data}/{n}_cohort.parquet", columns=["patient_id", "race"])
        ev = m03.load_events(f"{data}/{tag}_snomed_input.parquet", cohort)
        if args.check:
            cohort = cohort.iloc[:64].reset_index(drop=True)
        is_b = (cohort["race"] == BLACK).to_numpy()
        out_dir = f"{base}/{tag}/steering_runs"
        print(f"\n[DATA] {n}: {len(cohort):,} persons (Black {is_b.sum():,})")
        for cond in CONDS:
            pats = m03.make_patients(ev, cond)
            bat = Batcher(enc, [pats[int(p)] for p in cohort["patient_id"]])
            ref = np.load(f"{base}/{tag}/embeddings/{tag}_{cond}.npz")
            assert (ref["patient_id"][:len(cohort)] == cohort["patient_id"].to_numpy()).all()
            ref = ref[f"last_L{top}"][:len(cohort)].astype(np.float32)
            for L in args.layers:
                t0 = time.time()
                steer.attach(L)
                v_t = torch.tensor(v_np[L], device=device)
                r_t = torch.tensor(r_np[L], device=device)
                if args.check:
                    ok &= check_hook(enc, steer, bat, is_b, v_t, L)
                out = steer.run(bat, is_b, sets, v_t, r_t, args.batch_size)
                steer.detach()
                a0 = out["signed_a+0"].astype(np.float32)
                rel = np.linalg.norm(a0 - ref, axis=1) / np.linalg.norm(ref, axis=1)
                ok &= rel.max() < 1e-2
                d1 = np.linalg.norm(out["signed_a-1"].astype(np.float32) - a0, axis=1).mean()
                print(f"[CHECK] {n} {cond} L{L}: alpha=0 vs 03 last_L{top}: rel diff median "
                      f"{np.median(rel):.2e}, max {rel.max():.2e} | mean |h(alpha=-1) - h(0)| = {d1:.3f}")
                if not args.check:
                    os.makedirs(out_dir, exist_ok=True)
                    path = f"{out_dir}/steer_{cond}_L{L}.npz"
                    np.savez(path, patient_id=cohort["patient_id"].to_numpy(), **out)
                    print(f"[SAVED] {path} ({os.path.getsize(path) / 1024**2:.0f} MB, "
                          f"{(time.time() - t0) / 60:.1f} min)")
    print("\n" + ("[RESULT] checks PASS" if ok else "[RESULT] checks FAIL")
          + (" (check mode: nothing saved)" if args.check else ""))


if __name__ == "__main__":
    main()
