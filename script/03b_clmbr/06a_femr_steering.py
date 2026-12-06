#!/usr/bin/env python
# =============================================================================
# 06a (femr). Race steering inside CLMBR-T-base / MOTOR-T-base  [GPU; CPU works]
#
# femr adds the residual OUTSIDE each layer:  x = x + layers[j](x).  So to add
# c * v to the residual stream ENTERING layer L (same point where 03 / 05 measured
# last_L{L}, = GatorTron hidden_states[L]) we add c * v to the OUTPUT of layer
# L-1 with a forward hook; layers L..end then run normally, out_norm is applied,
# and the final last-token state (last_L{n_layers}) is saved for 06b, which
# scores it with the frozen 04 head (default last_L12).
# The vector is added at every token of the person; the model is causal, so the
# last token's layer-L state moves by exactly c * v (checked with --check).
#
# Steering modes (coefficient c_i per person, as in the GatorTron 06a):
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
#       one (N x H) float16 array per setting, key "{mode}_a{alpha:+g}"
#
# Usage:
#   python 06a_femr_steering.py --check                     # 64 persons: hook math + alpha=0 checks
#   python 06a_femr_steering.py --model_tag clmbr-t-base    # L6, L3, L9 for all outcomes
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
    spec = importlib.util.spec_from_file_location("femr03", f"{HERE}/03_extract_femr_embeddings.py")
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


class Steerer:
    """Adds coef_token * vec to the output of layers[L-1] (= residual entering L)."""

    def __init__(self, enc):
        self.enc, self.coef, self.vec, self.handle = enc, None, None, None

    def attach(self, L):
        assert 1 <= L < self.enc.n_layers, f"steering layer must be in 1..{self.enc.n_layers - 1}"
        self.detach()
        self.handle = self.enc.model.transformer.layers[L - 1].register_forward_hook(self._hook)

    def detach(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None

    def _hook(self, module, inp, out):
        if self.coef is None:
            return None
        return out + (self.coef[:, None] * self.vec[None, :]).to(out.dtype)

    @torch.no_grad()
    def run(self, patients, is_b, sets, vec_v, vec_r, batch_size):
        """Final last-token state for every setting; rows in the order of `patients`."""
        enc, dev = self.enc, self.enc.device
        n, H, top = len(patients), enc.H, enc.n_layers
        out = {skey(m, a): np.zeros((n, H), np.float16) for m, a in sets}
        t0 = time.time()
        for bi, b in enumerate(range(0, n, batch_size)):
            chunk = patients[b:b + batch_size]
            data, batch = enc.batch(chunk)
            lens = torch.as_tensor(np.asarray(data["transformer"]["patient_lengths"]),
                                   dtype=torch.long, device=dev)
            ends = torch.cumsum(lens, 0) - 1
            sign = torch.as_tensor(np.where(is_b[b:b + len(chunk)], 1.0, -1.0),
                                   dtype=torch.float32, device=dev)
            for mode, a in sets:
                c = torch.full_like(sign, a / 2) if mode == "uniform" else sign * a / 2
                self.coef = torch.repeat_interleave(c, lens)          # per token
                self.vec = vec_r if mode == "random" else vec_v
                _, res = enc.model(**batch)
                out[skey(mode, a)][b:b + len(chunk)] = res["representations"][ends].float().cpu().numpy()
            self.coef = None
            if bi % 20 == 0:
                done = min(b + batch_size, n)
                print(f"      {done:>7,}/{n:,} ({done * len(sets) / (time.time() - t0):.0f} "
                      f"person-forwards/s)", flush=True)
        return out


def check_hook(enc, steer, patients, is_b, v, L):
    """Hook math: residual entering L moves by exactly c*v at every token."""
    data, batch = enc.batch(patients)
    lens = torch.as_tensor(np.asarray(data["transformer"]["patient_lengths"]), dtype=torch.long,
                           device=enc.device)
    cap = {}
    h = enc.model.transformer.layers[L].register_forward_pre_hook(
        lambda m, a: cap.__setitem__("x", a[0].detach().clone()))
    with torch.no_grad():
        steer.coef = None
        enc.model(**batch)
        x0 = cap["x"]
        c = torch.as_tensor(np.where(is_b, 0.5, -0.5), dtype=torch.float32, device=enc.device)
        steer.coef, steer.vec = torch.repeat_interleave(c, lens), v
        enc.model(**batch)
        x1 = cap["x"]
        steer.coef = None
    h.remove()
    want = torch.repeat_interleave(c, lens)[:, None] * v[None, :]
    err = ((x1 - x0) - want).abs().max().item() / (want.abs().max().item() + 1e-8)
    print(f"[CHECK-HOOK] L{L}: residual entering layer {L} shifted by c*v at every token, "
          f"max rel err {err:.1e}")
    return err < 1e-3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--model_tag", default="clmbr-t-base")
    ap.add_argument("--model_dir", default=None, help="default: {root}/model/{model_tag}")
    ap.add_argument("--names", nargs="+", default=NAMES)
    ap.add_argument("--layers", nargs="+", type=int, default=LAYERS)
    ap.add_argument("--pool", default="last", choices=["last", "mean"],
                    help="which 05 vectors to use (scored rep is always the final last token)")
    ap.add_argument("--batch_size", type=int, default=1024, help="persons per batch")
    ap.add_argument("--check", action="store_true", help="64 persons of the first outcome; no saving")
    args = ap.parse_args()
    tag = args.model_tag
    model_dir = args.model_dir or f"{args.root}/model/{tag}"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[ENV] torch {torch.__version__} | device={device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    m03 = load_03()
    enc = m03.Encoder(model_dir, device, layers=[])          # no capture hooks needed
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
            plist = [pats[int(p)] for p in cohort["patient_id"]]
            ref = np.load(f"{base}/{tag}/embeddings/{tag}_{cond}.npz")
            assert (ref["patient_id"][:len(cohort)] == cohort["patient_id"].to_numpy()).all()
            ref = ref[f"last_L{top}"][:len(cohort)].astype(np.float32)
            for L in args.layers:
                t0 = time.time()
                steer.attach(L)
                v_t = torch.tensor(v_np[L], device=device)
                r_t = torch.tensor(r_np[L], device=device)
                if args.check:
                    ok &= check_hook(enc, steer, plist, is_b, v_t, L)
                out = steer.run(plist, is_b, sets, v_t, r_t, args.batch_size)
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
