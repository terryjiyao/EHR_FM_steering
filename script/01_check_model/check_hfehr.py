#!/usr/bin/env python
# =============================================================================
# 00. Smoke test for a downloaded hf-ehr model (Context Clues, e.g. gpt-base-4096-clmbr)
#   Counterpart of check_clmbr.py for models loaded with
#   transformers + hf_ehr instead of femr.
#   (1) load tokenizer + model from a local directory (offline)
#   (2) list vocab codes by prefix; print Race / Gender / Ethnicity codes and
#       check the codes used in 02*_build_*_inputs.py
#   (3) toy patient with race = Black vs race = White: show which tokens survive
#       tokenization and compare last-layer hidden states (the representation
#       we will probe), not the logits
#   (4) print the module tree, to find where 06a-style hooks can go later
#
# Usage (hfehr env, on a compute node):
#   HF_HUB_OFFLINE=1 python script/01_check_model/check_hfehr.py \
#       --model_dir model/gpt-base-4096-clmbr
# =============================================================================
import argparse
import collections
import datetime
import os
import shutil
import tempfile

import torch
from transformers import AutoModelForCausalLM
from hf_ehr.config import Event
from hf_ehr.data.tokenization import CLMBRTokenizer

# same codes as 02*_build_*_inputs.py / femr/00_check_clmbr.py
CODES_02 = {"birth": "SNOMED/3950001", "male": "Gender/M", "female": "Gender/F",
            "white": "Race/5", "black": "Race/3"}


def ev(code, t):
    return Event(code=code, value=None, unit=None, start=t, end=None, omop_table=None)


def load_tokenizer(model_dir):
    """CLMBRTokenizer.from_pretrained() only accepts a Hub repo id (it always calls
    hf_hub_download), so build it from the local tokenizer_config.json instead.
    The config is copied to a temp folder because the tokenizer creates a
    versions/ subfolder next to it, which we do not want inside model/."""
    src = os.path.join(model_dir, "tokenizer_config.json")
    tmp = tempfile.mkdtemp(prefix="hfehr_tok_")
    shutil.copy(src, tmp)
    return CLMBRTokenizer(path_to_tokenizer_config=os.path.join(tmp, "tokenizer_config.json"))


def vocab_codes(tok):
    """Token strings in the tokenizer vocab (format-tolerant)."""
    try:
        v = tok.get_vocab()
    except Exception as e:  # noqa: BLE001
        print(f"[DICT] get_vocab() failed ({e}); grep the json files in model_dir instead")
        return []
    toks = list(v.keys())
    print(f"[DICT] vocab size {len(toks):,} | example tokens {toks[:3]}")
    return toks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    args = ap.parse_args()

    # (1) load
    tok = load_tokenizer(args.model_dir)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir).eval()
    n_par = sum(p.numel() for p in model.parameters())
    cfg = model.config
    print(f"[MODEL] {type(model).__name__} | {n_par / 1e6:.1f}M parameters | "
          f"layers {getattr(cfg, 'n_layer', getattr(cfg, 'num_hidden_layers', '?'))} | "
          f"hidden {getattr(cfg, 'n_embd', getattr(cfg, 'hidden_size', '?'))} | "
          f"max positions {getattr(cfg, 'n_positions', getattr(cfg, 'max_position_embeddings', '?'))}")

    # (2) vocabulary
    toks = vocab_codes(tok)
    if toks:
        by_prefix = collections.Counter(t.split("/")[0] for t in toks)
        print("[DICT] tokens by prefix (top 15):\n   " + "\n   ".join(
            f"{k:<16s} {v:>7,}" for k, v in by_prefix.most_common(15)))
        for pre in ["Race", "Gender", "Ethnicity"]:
            print(f"[DICT] {pre}: {sorted(t for t in toks if t.startswith(pre + '/'))}")
        ts = set(toks)
        for k, c in CODES_02.items():
            hit = c in ts or any(t.startswith(c + " ") or t.startswith(c + "||") for t in ts)
            print(f"[CHECK] 02 code {k:<7s} {c:<16s} in vocab: {hit}")

    # (3) toy race-swap pair: birth + sex + race, then 3 diagnoses
    def patient(race_code):
        t0 = datetime.datetime(1960, 1, 1)
        return [ev(CODES_02["birth"], t0), ev(CODES_02["female"], t0), ev(race_code, t0),
                ev("SNOMED/38341003", datetime.datetime(2012, 3, 1)),   # hypertension
                ev("SNOMED/44054006", datetime.datetime(2014, 6, 1)),   # T2D
                ev("SNOMED/55822004", datetime.datetime(2015, 9, 1))]   # hyperlipidemia

    reps = {}
    for name in ["black", "white"]:
        p = patient(CODES_02[name])
        try:
            print(f"[TOK] race={name}: {tok.convert_events_to_tokens(p)}")
        except Exception as e:  # noqa: BLE001
            print(f"[TOK] convert_events_to_tokens failed: {e}")
        batch = tok([p], add_special_tokens=True, return_tensors="pt")
        print(f"[TOK] race={name}: input_ids {batch['input_ids'].tolist()}")
        with torch.no_grad():
            out = model(**batch, output_hidden_states=True)
        h = out.hidden_states[-1][0].float()            # [seq, hidden]
        reps[name] = h
        print(f"[RUN] race={name}: n hidden-state tensors {len(out.hidden_states)} | "
              f"last layer {tuple(h.shape)} | logits {tuple(out.logits.shape)}")
    b, w = reps["black"], reps["white"]
    if b.shape == w.shape:
        d = (b - w).norm(dim=-1) / w.norm(dim=-1)
        print(f"[PAIR] relative |h_B - h_W| per position: {d.numpy().round(4).tolist()}")
        print("       (all ~0 -> the race code was dropped or mapped to the same token)")
    else:
        print(f"[PAIR] different lengths {tuple(b.shape)} vs {tuple(w.shape)}: one race "
              "code was dropped by the tokenizer; check the [TOK] lines above")

    # (4) module tree, depth <= 3, for hooks later
    print("[MODULES]")
    for n, m in model.named_modules():
        if n and n.count(".") <= 2:
            print(f"   {n:<45s} {type(m).__name__}")


if __name__ == "__main__":
    main()
