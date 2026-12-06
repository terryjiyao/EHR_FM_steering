#!/usr/bin/env python
# =============================================================================
# 03 (femr). Frozen CLMBR-T-base / MOTOR-T-base representations for the PMBB
#            outcome cohorts, from the 02e inputs.  [GPU recommended; CPU works]
#
# Input  : {ROOT}/disease_data/{n}/{tag}_snomed_input.parquet   (02e; MEDS long table)
#          birth / gender / race at date of birth, then the 3 input diagnoses
# Conditions (same names as the GatorTron text conditions):
#   text_with_race  : race code of the true race
#   text_no_race    : race token removed
#   text_race_black : race code set to Race/3 for everyone   (contrast pair)
#   text_race_white : race code set to Race/5 for everyone
#
# Layers (femr adds the residual OUTSIDE each layer: x = x + layer(x)):
#   L{k}, k in LAYERS : residual stream entering transformer.layers[k]
#                       (= GatorTron hidden_states[k]); captured by a pre-hook
#   L{n_layers}       : final representation = out_norm(residual) (= GatorTron L24)
# Pooling per person:
#   last_L{k} : last token (the last diagnosis). CLMBR / MOTOR are causal, so only
#               this token has seen the whole input -> MAIN representation
#   mean_L{k} : mean over the person's tokens (secondary; birth / gender tokens
#               come before race and never see it)
#
# Output : {ROOT}/result/{name}/{tag}/embeddings/{tag}_{condition}.npz with
#          patient_id (N,), n_tokens (N,), last_L{k} / mean_L{k} (N, H) float16
#          rows in cohort order (same as the GatorTron files)
#
# Usage:
#   python 03_extract_femr_embeddings.py --debug 4          # 4 persons: print inputs, shapes, checks
#   python 03_extract_femr_embeddings.py --model_tag clmbr-t-base
# =============================================================================
import argparse
import os
import time

import datasets
import numpy as np
import pandas as pd
import torch
import femr.models.processor
import femr.models.tokenizer
import femr.models.transformer

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
NAMES  = ["ckd", "t2d", "cihd", "hypothyroidism"]
CONDS  = ["text_with_race", "text_no_race", "text_race_black", "text_race_white"]
LAYERS = [3, 6, 9]                                  # + final layer (out_norm) added automatically
RACE_CODE = {"Black or African American": "Race/3", "White": "Race/5"}


# -----------------------------------------------------------------------------
# inputs
# -----------------------------------------------------------------------------
def load_events(path, cohort):
    ev = pd.read_parquet(path)
    t = pd.to_datetime(ev["time"])
    ev["time"] = t.dt.tz_convert(None) if t.dt.tz is not None else t
    # within a timestamp keep birth -> gender -> race -> dx (as written by 02)
    order = {"birth": 0, "gender": 1, "race": 2, "dx": 3}
    ev["_o"] = ev["kind"].map(order).fillna(9)
    ev = ev.sort_values(["patient_id", "time", "_o"], kind="stable").drop(columns="_o")
    # the race code in the events must be the true race of the cohort row
    race = ev[ev.kind == "race"].set_index("patient_id")["code"]
    truth = cohort.set_index("patient_id")["race"].map(RACE_CODE)
    bad = (race.reindex(truth.index) != truth).sum()
    assert bad == 0, f"{bad} persons: race code in events != cohort race"
    return ev


def make_patients(ev, cond):
    e = ev
    if cond == "text_no_race":
        e = ev[ev.kind != "race"]
    elif cond in ("text_race_black", "text_race_white"):
        e = ev.copy()
        e.loc[e.kind == "race", "code"] = RACE_CODE[
            "Black or African American" if cond == "text_race_black" else "White"]
    pats = {}
    for pid, g in e.groupby("patient_id", sort=False):
        events, last_t = [], None
        for t, c in zip(g["time"].dt.to_pydatetime(), g["code"]):
            if t != last_t:
                events.append({"time": t, "measurements": []})
                last_t = t
            events[-1]["measurements"].append({"code": c})
        pats[int(pid)] = {"patient_id": int(pid), "events": events}
    return pats


# -----------------------------------------------------------------------------
# model
# -----------------------------------------------------------------------------
def to_device(x, device):
    if isinstance(x, dict):
        return {k: to_device(v, device) for k, v in x.items()}
    return x.to(device) if isinstance(x, torch.Tensor) else x


class Encoder:
    def __init__(self, model_dir, device, layers):
        self.tok = femr.models.tokenizer.FEMRTokenizer.from_pretrained(model_dir)
        self.proc = femr.models.processor.FEMRBatchProcessor(self.tok)
        self.model = femr.models.transformer.FEMRModel.from_pretrained(model_dir).eval().to(device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device = device
        tr = self.model.transformer
        self.n_layers = len(tr.layers)
        self.H = tr.config.hidden_size
        self.layers = [k for k in layers if k < self.n_layers]
        self.keys = self.layers + [self.n_layers]
        self.cap = {}
        for k in self.layers:      # pre-hook input = residual stream entering layer k
            tr.layers[k].register_forward_pre_hook(
                lambda m, a, k=k: self.cap.__setitem__(k, a[0].detach()))
        self.fmt = datasets.formatting.get_formatter("pt")

    def batch(self, patients):
        c = self.proc.creator
        c.start_batch()
        for p in patients:
            c.add_patient(p)
        data = self.fmt.recursive_tensorize(c.get_batch_data())
        return data, to_device(self.proc.collate([data]), self.device)

    @torch.no_grad()
    def encode(self, patients, batch_size, debug=False):
        n = len(patients)
        out = {f"{pool}_L{k}": np.zeros((n, self.H), np.float16)
               for pool in ("last", "mean") for k in self.keys}
        n_tok = np.zeros(n, np.int32)
        t0 = time.time()
        for b in range(0, n, batch_size):
            chunk = patients[b:b + batch_size]
            data, batch = self.batch(chunk)
            self.cap.clear()
            _, res = self.model(**batch)
            # collate() turns patient_lengths back into numpy (in place)
            lens = torch.as_tensor(np.asarray(data["transformer"]["patient_lengths"]),
                                   dtype=torch.long, device=self.device)
            assert len(lens) == len(chunk) and (lens > 0).all(), "a person has no tokens"
            ends = torch.cumsum(lens, 0)
            seg = torch.repeat_interleave(torch.arange(len(chunk), device=self.device), lens)
            pid_tok = res["patient_ids"].cpu().numpy()
            assert (pid_tok[(ends - 1).cpu().numpy()] == [p["patient_id"] for p in chunk]).all()
            hs = {**{k: self.cap[k] for k in self.layers}, self.n_layers: res["representations"]}
            for k, h in hs.items():
                h = h.float()
                assert h.shape == (int(lens.sum()), self.H), f"L{k}: {tuple(h.shape)}"
                mean = torch.zeros(len(chunk), self.H, device=h.device).index_add_(0, seg, h)
                mean /= lens[:, None]
                out[f"last_L{k}"][b:b + len(chunk)] = h[ends - 1].cpu().numpy()
                out[f"mean_L{k}"][b:b + len(chunk)] = mean.cpu().numpy()
                if debug:
                    print(f"   [DEBUG] L{k:<2d} hidden {tuple(h.shape)} (tokens x H, all persons "
                          f"concatenated) | per-person tokens {lens.tolist()}")
            n_tok[b:b + len(chunk)] = lens.cpu().numpy()
            if (b // batch_size) % 20 == 0 and not debug:
                done = min(b + batch_size, n)
                print(f"   {done:>7,}/{n:,}  {done / (time.time() - t0):.0f} persons/s", flush=True)
        return out, n_tok


# -----------------------------------------------------------------------------
# main
# -----------------------------------------------------------------------------
def checks(res, cohort, layers_all):
    """Pair / condition consistency, mirrors the GatorTron 03 checks."""
    is_b = (cohort["race"] == "Black or African American").to_numpy()
    nt = {c: r[1] for c, r in res.items()}
    if {"text_with_race", "text_no_race"} <= set(res):
        d = nt["text_with_race"] - nt["text_no_race"]
        print(f"[CHECK] tokens(with_race) - tokens(no_race): {np.unique(d).tolist()} (expect [1])")
    if {"text_race_black", "text_race_white"} <= set(res):
        same = (nt["text_race_black"] == nt["text_race_white"]).all()
        print(f"[CHECK] pair has identical token counts: {same}")
        for k in layers_all:
            for pool in ("last", "mean"):
                key = f"{pool}_L{k}"
                hb = res["text_race_black"][0][key].astype(np.float32)
                hw = res["text_race_white"][0][key].astype(np.float32)
                dd = hb - hw
                v = dd.mean(0)
                cos = (dd @ v) / (np.linalg.norm(dd, axis=1) * np.linalg.norm(v) + 1e-8)
                ratio = np.linalg.norm(v) / np.linalg.norm(hw, axis=1).mean()
                by = {r: round(float(np.median(cos[m])), 3)
                      for r, m in [("Black", is_b), ("White", ~is_b)]}
                print(f"[CHECK-PAIR] {key:<10s} |mean diff|/|h| = {ratio:.4f} | median "
                      f"cos(d_i, mean d) = {np.median(cos):.3f} | by true race {by}")
        if "text_with_race" in res:
            key = f"last_L{layers_all[-1]}"
            hw_ = res["text_with_race"][0][key].astype(np.float32)
            ref = np.where(is_b[:, None], res["text_race_black"][0][key],
                           res["text_race_white"][0][key]).astype(np.float32)
            rel = np.linalg.norm(hw_ - ref, axis=1) / np.linalg.norm(ref, axis=1)
            print(f"[CHECK] with_race == matching pair member ({key}): max rel diff {rel.max():.1e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--model_tag", default="clmbr-t-base")
    ap.add_argument("--model_dir", default=None, help="default: {root}/model/{model_tag}")
    ap.add_argument("--names", nargs="+", default=NAMES)
    ap.add_argument("--conditions", nargs="+", default=CONDS)
    ap.add_argument("--layers", nargs="+", type=int, default=LAYERS)
    ap.add_argument("--batch_size", type=int, default=1024, help="persons per batch")
    ap.add_argument("--debug", type=int, default=0, help="run N persons of the first outcome, no saving")
    args = ap.parse_args()
    tag = args.model_tag
    model_dir = args.model_dir or f"{args.root}/model/{tag}"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[ENV] torch {torch.__version__} | device={device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    enc = Encoder(model_dir, device, args.layers)
    print(f"[MODEL] {tag} ({model_dir}) | {enc.n_layers} layers, hidden {enc.H} | "
          f"saving L{enc.keys} (last + mean pooled)")

    names = args.names[:1] if args.debug else args.names
    for n in names:
        data_dir = f"{args.root}/disease_data/{n}"
        out_dir = f"{args.root}/result/{n}/{tag}/embeddings"
        cohort = pd.read_parquet(f"{data_dir}/{n}_cohort.parquet", columns=["patient_id", "race"])
        ev = load_events(f"{data_dir}/{tag}_snomed_input.parquet", cohort)
        if args.debug:
            cohort = cohort.iloc[:args.debug].reset_index(drop=True)
        print(f"\n[DATA] {n}: {len(cohort):,} persons | {ev.patient_id.nunique():,} with events")
        res = {}
        for cond in args.conditions:
            pats = make_patients(ev, cond)
            missing = [p for p in cohort["patient_id"] if int(p) not in pats]
            assert not missing, f"{len(missing)} cohort persons without events"
            plist = [pats[int(p)] for p in cohort["patient_id"]]
            if args.debug:
                print(f"\n[DEBUG] {cond}: first person")
                for e in plist[0]["events"]:
                    print(f"   {e['time'].date()}  {[m['code'] for m in e['measurements']]}")
            print(f"[RUN] {n} | {cond}", flush=True)
            out, n_tok = enc.encode(plist, args.batch_size, debug=bool(args.debug))
            bad = [k for k, v in out.items() if not np.isfinite(v).all()]
            if bad:
                print(f"[WARN] non-finite values in {bad}")
            print(f"   tokens per person: {pd.Series(n_tok).value_counts().sort_index().to_dict()}")
            res[cond] = (out, n_tok)
            if not args.debug:
                path = f"{out_dir}/{tag}_{cond}.npz"
                os.makedirs(os.path.dirname(path), exist_ok=True)
                np.savez(path, patient_id=cohort["patient_id"].to_numpy(), n_tokens=n_tok, **out)
                print(f"   saved {path} ({os.path.getsize(path) / 1024**2:.0f} MB)")
        checks(res, cohort, enc.keys)
    print("\nDone." + (" (debug: nothing saved)" if args.debug else ""))


if __name__ == "__main__":
    main()