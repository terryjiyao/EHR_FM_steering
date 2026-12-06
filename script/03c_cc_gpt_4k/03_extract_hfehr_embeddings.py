#!/usr/bin/env python
# =============================================================================
# 03 (hf-ehr). Frozen Context Clues GPT (gpt-base-4096-clmbr) representations
#              for the PMBB outcome cohorts, from the 02e inputs.  [GPU recommended; CPU works]
#   hf-ehr counterpart of femr/03_extract_femr_embeddings.py: same conditions,
#   same layer convention, same output layout, so 04 / 05 / steering_probe run unchanged.
#
# Input  : {ROOT}/disease_data/{n}/{tag}_snomed_input.parquet   (02e; MEDS long table)
#          birth / gender / race at date of birth, then the 3 input diagnoses
# Conditions (same names as GatorTron / femr):
#   text_with_race  : race code of the true race
#   text_no_race    : race token removed
#   text_race_black : race code set to Race/3 for everyone   (contrast pair)
#   text_race_white : race code set to Race/5 for everyone
#
# Tokens: CLMBRTokenizer -> [CLS] [BOS] birth gender race dx dx dx [EOS] (no time tokens)
# Layers: GPT2 hidden_states[k] = residual stream entering transformer.h[k]
#         (= femr L{k} = GatorTron hidden_states[k]); hidden_states[n_layer] is after ln_f
#         (= femr out_norm). Steering at layer k later hooks the OUTPUT of h[k-1].
# Pooling per person (event tokens = all tokens except special tokens):
#   last_L{k} : last EVENT token (the last diagnosis, the position before [EOS]);
#               causal model -> only this event token has seen the whole record.
#               MAIN representation, same choice as clmbr-t-base
#   mean_L{k} : mean over the person's event tokens (secondary)
#   eos_L{final} : the [EOS] token of the final layer (reference only; probed by 04 too)
#
# Output : {ROOT}/result/{name}/{tag}/embeddings/{tag}_{condition}.npz with
#          patient_id (N,), n_tokens (N,) = event tokens, truncated (N,) bool,
#          last_L{k} / mean_L{k} / eos_L{final} (N, H) float16, rows in cohort order
#
# Usage (hfehr env):
#   HF_HUB_OFFLINE=1 python 03_extract_hfehr_embeddings.py --debug 4      # 4 persons: tokens, shapes, checks
#   HF_HUB_OFFLINE=1 python 03_extract_hfehr_embeddings.py --model_tag gpt-base-4096-clmbr
# =============================================================================
import argparse
import os
import shutil
import tempfile
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM
from hf_ehr.config import Event
from hf_ehr.data.tokenization import CLMBRTokenizer

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
NAMES  = ["ckd", "t2d", "cihd", "hypothyroidism"]
CONDS  = ["text_with_race", "text_no_race", "text_race_black", "text_race_white"]
LAYERS = [3, 6, 9]                                  # + final layer (after ln_f) added automatically
RACE_CODE = {"Black or African American": "Race/3", "White": "Race/5"}


# -----------------------------------------------------------------------------
# inputs (identical to femr/03)
# -----------------------------------------------------------------------------
def load_events(path, cohort):
    ev = pd.read_parquet(path)
    t = pd.to_datetime(ev["time"])
    ev["time"] = t.dt.tz_convert(None) if t.dt.tz is not None else t
    # within a timestamp keep birth -> gender -> race -> dx (as written by 02)
    order = {"birth": 0, "gender": 1, "race": 2, "dx": 3}
    ev["_o"] = ev["kind"].map(order).fillna(9)
    ev = ev.sort_values(["patient_id", "time", "_o"], kind="stable").drop(columns="_o")
    race = ev[ev.kind == "race"].set_index("patient_id")["code"]
    truth = cohort.set_index("patient_id")["race"].map(RACE_CODE)
    bad = (race.reindex(truth.index) != truth).sum()
    assert bad == 0, f"{bad} persons: race code in events != cohort race"
    return ev


def make_patients(ev, cond):
    """{patient_id: [hf_ehr Event, ...]} in time order."""
    e = ev
    if cond == "text_no_race":
        e = ev[ev.kind != "race"]
    elif cond in ("text_race_black", "text_race_white"):
        e = ev.copy()
        e.loc[e.kind == "race", "code"] = RACE_CODE[
            "Black or African American" if cond == "text_race_black" else "White"]
    pats = {}
    for pid, g in e.groupby("patient_id", sort=False):
        pats[int(pid)] = [Event(code=c, value=None, unit=None, start=t, end=None, omop_table=None)
                          for t, c in zip(g["time"].dt.to_pydatetime(), g["code"])]
    return pats


# -----------------------------------------------------------------------------
# model
# -----------------------------------------------------------------------------
def load_tokenizer(model_dir):
    """CLMBRTokenizer.from_pretrained() only accepts a Hub repo id, so build it from
    a temp copy of the local tokenizer_config.json (same as check_hfehr.py / 02e)."""
    tmp = tempfile.mkdtemp(prefix="hfehr_tok_")
    shutil.copy(os.path.join(model_dir, "tokenizer_config.json"), tmp)
    return CLMBRTokenizer(path_to_tokenizer_config=os.path.join(tmp, "tokenizer_config.json"))


class Encoder:
    def __init__(self, model_dir, device, layers):
        self.tok = load_tokenizer(model_dir)
        lm = AutoModelForCausalLM.from_pretrained(model_dir).eval()
        self.model = lm.transformer.to(device)       # GPT2Model: skip the LM head / logits
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device = device
        cfg = lm.config
        self.n_layers = cfg.n_layer
        self.H = cfg.n_embd
        self.max_len = cfg.n_positions
        self.layers = [k for k in layers if 0 < k < self.n_layers]
        self.keys = self.layers + [self.n_layers]
        self.special = set(int(i) for i in self.tok.all_special_ids)
        self.eos = self.tok.eos_token_id
        self.unk = getattr(self.tok, "unk_token_id", None)
        pad = self.tok.pad_token_id
        self.pad = int(pad) if pad is not None else 0

    def tokenize(self, patients):
        """list of input_id lists (with special tokens); hf_ehr accepts a batch of event lists."""
        enc = self.tok(patients, add_special_tokens=True)
        ids = enc["input_ids"]
        ids = ids.tolist() if hasattr(ids, "tolist") else ids
        return [list(map(int, x)) for x in ids]

    @torch.no_grad()
    def encode(self, patients, batch_size, debug=False):
        n = len(patients)
        out = {f"{pool}_L{k}": np.zeros((n, self.H), np.float16)
               for pool in ("last", "mean") for k in self.keys}
        out[f"eos_L{self.n_layers}"] = np.zeros((n, self.H), np.float16)
        n_tok = np.zeros(n, np.int32)
        trunc = np.zeros(n, bool)
        stats = {"not_eos_end": 0, "last_ev_not_len-2": 0, "unk": 0}
        t0 = time.time()
        for b in range(0, n, batch_size):
            chunk = patients[b:b + batch_size]
            ids = self.tokenize(chunk)
            assert len(ids) == len(chunk)
            L = max(len(x) for x in ids)
            inp = torch.full((len(ids), L), self.pad, dtype=torch.long)
            att = torch.zeros((len(ids), L), dtype=torch.long)
            ev_mask = torch.zeros((len(ids), L), dtype=torch.bool)
            last_pos, eos_pos = [], []
            for i, x in enumerate(ids):               # right padding: causal model, real tokens unaffected
                inp[i, :len(x)] = torch.tensor(x)
                att[i, :len(x)] = 1
                ev_pos = [j for j, t in enumerate(x) if t not in self.special]
                assert ev_pos, f"person {b + i}: no event tokens"
                ev_mask[i, ev_pos] = True
                last_pos.append(ev_pos[-1])
                eos_pos.append(len(x) - 1)
                stats["not_eos_end"] += int(x[-1] != self.eos)
                stats["last_ev_not_len-2"] += int(ev_pos[-1] != len(x) - 2)
                stats["unk"] += int(self.unk is not None and self.unk in x)
                trunc[b + i] = len(x) >= self.max_len
                n_tok[b + i] = len(ev_pos)
            inp, att, ev_mask = inp.to(self.device), att.to(self.device), ev_mask.to(self.device)
            res = self.model(input_ids=inp, attention_mask=att, output_hidden_states=True)
            hs = res.hidden_states
            assert len(hs) == self.n_layers + 1, f"{len(hs)} hidden states"
            r = torch.arange(len(ids), device=self.device)
            lp = torch.tensor(last_pos, device=self.device)
            ep = torch.tensor(eos_pos, device=self.device)
            m = ev_mask.float()
            for k in self.keys:
                h = hs[k].float()
                assert h.shape == (len(ids), L, self.H), f"L{k}: {tuple(h.shape)}"
                mean = (h * m[..., None]).sum(1) / m.sum(1, keepdim=True)
                out[f"last_L{k}"][b:b + len(ids)] = h[r, lp].cpu().numpy()
                out[f"mean_L{k}"][b:b + len(ids)] = mean.cpu().numpy()
                if k == self.n_layers:
                    out[f"eos_L{k}"][b:b + len(ids)] = h[r, ep].cpu().numpy()
                if debug:
                    print(f"   [DEBUG] L{k:<2d} hidden {tuple(h.shape)} (persons x padded len x H)")
            if debug:
                for i, x in enumerate(ids):
                    print(f"   [DEBUG] person {b + i}: {self.tok.convert_ids_to_tokens(x)} | "
                          f"last event pos {last_pos[i]} | eos pos {eos_pos[i]}")
            if (b // batch_size) % 20 == 0 and not debug:
                done = min(b + batch_size, n)
                print(f"   {done:>7,}/{n:,}  {done / (time.time() - t0):.0f} persons/s", flush=True)
        print(f"   [CHECK] seq not ending in [EOS]: {stats['not_eos_end']} | last event token not at "
              f"len-2: {stats['last_ev_not_len-2']} | persons with [UNK]: {stats['unk']} | "
              f"truncated: {int(trunc.sum())}  (expect all 0)")
        return out, n_tok, trunc


# -----------------------------------------------------------------------------
# checks (same as femr/03)
# -----------------------------------------------------------------------------
def checks(res, cohort, layers_all):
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
    ap.add_argument("--model_tag", default="gpt-base-4096-clmbr")
    ap.add_argument("--model_dir", default=None, help="default: {root}/model/{model_tag}")
    ap.add_argument("--names", nargs="+", default=NAMES)
    ap.add_argument("--conditions", nargs="+", default=CONDS)
    ap.add_argument("--layers", nargs="+", type=int, default=LAYERS)
    ap.add_argument("--batch_size", type=int, default=512, help="persons per batch")
    ap.add_argument("--debug", type=int, default=0, help="run N persons of the first outcome, no saving")
    args = ap.parse_args()
    tag = args.model_tag
    model_dir = args.model_dir or f"{args.root}/model/{tag}"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[ENV] torch {torch.__version__} | device={device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    enc = Encoder(model_dir, device, args.layers)
    print(f"[MODEL] {tag} ({model_dir}) | {enc.n_layers} layers, hidden {enc.H}, max len "
          f"{enc.max_len} | saving L{enc.keys} (last event + mean) + eos_L{enc.n_layers} | "
          f"special ids {sorted(enc.special)} | eos {enc.eos} | pad {enc.pad}")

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
                for e in plist[0]:
                    print(f"   {e.start.date()}  {e.code}")
            print(f"[RUN] {n} | {cond}", flush=True)
            out, n_tok, trunc = enc.encode(plist, args.batch_size, debug=bool(args.debug))
            bad = [k for k, v in out.items() if not np.isfinite(v).all()]
            if bad:
                print(f"[WARN] non-finite values in {bad}")
            print(f"   event tokens per person: {pd.Series(n_tok).value_counts().sort_index().to_dict()}")
            res[cond] = (out, n_tok)
            if not args.debug:
                path = f"{out_dir}/{tag}_{cond}.npz"
                os.makedirs(os.path.dirname(path), exist_ok=True)
                np.savez(path, patient_id=cohort["patient_id"].to_numpy(), n_tokens=n_tok,
                         truncated=trunc, **out)
                print(f"   saved {path} ({os.path.getsize(path) / 1024**2:.0f} MB)")
        checks(res, cohort, enc.keys)
    print("\nDone." + (" (debug: nothing saved)" if args.debug else ""))


if __name__ == "__main__":
    main()
