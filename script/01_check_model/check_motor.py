#!/usr/bin/env python
# =============================================================================
# 00b. Smoke test for MOTOR-T-base (counterpart of 00_check_clmbr.py)
#   The MOTOR release has a different layout from CLMBR (a `dictionary` file
#   and a `model/` folder, no config.json / model.safetensors), so this script
#   first FINDS OUT what it is, then tries to load and run it:
#   (1) environment: python, torch, femr, jax / haiku / flax versions
#   (2) files: size and detected format of every file (safetensors, torch zip,
#       msgpack, pickle, json, numpy, text) -- nothing is unpickled
#   (3) README: install / import / usage lines and code blocks
#   (4) dictionary: structure, size, Race / Gender / birth codes, ICD10CM present?
#   (5) weights: parameter names, shapes and total size (safetensors / torch
#       weights_only / msgpack-flax), so we know whether it is PyTorch or JAX
#   (6) femr 0.2.3 loaders on the model folder; if one works, the same race-swap
#       pair test and module tree as 00_check_clmbr.py
#
# Usage:
#   python 00b_check_motor.py                       # model in {ROOT}/model/motor-t-base
#   python 00b_check_motor.py --model_dir /path/to/motor-t-base
# =============================================================================
import argparse
import collections
import datetime
import importlib.metadata as md
import json
import os
import re
import traceback

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
CODES = {"female": "Gender/F", "black": "Race/3", "white": "Race/5"}
DX = ["SNOMED/38341003", "SNOMED/44054006", "SNOMED/55822004"]   # toy diagnoses (as in 00)


def hr(title):
    print(f"\n{'=' * 8} {title} {'=' * (60 - len(title))}")


# -----------------------------------------------------------------------------
# (1) environment
# -----------------------------------------------------------------------------
def env():
    hr("(1) ENVIRONMENT")
    import sys
    print(f"   python {sys.version.split()[0]}")
    for p in ["torch", "femr", "meds", "transformers", "xformers", "safetensors",
              "msgpack", "jax", "jaxlib", "dm-haiku", "flax", "optax"]:
        try:
            print(f"   {p:<13s} {md.version(p)}")
        except md.PackageNotFoundError:
            print(f"   {p:<13s} -")


# -----------------------------------------------------------------------------
# (2) files and formats
# -----------------------------------------------------------------------------
def sniff(path):
    with open(path, "rb") as fh:
        head = fh.read(16)
    if head[:2] == b"PK":
        return "zip (torch.save / npz)"
    if head[:6] == b"\x93NUMPY":
        return "numpy .npy"
    if head[:1] == b"\x80":
        return "pickle"
    if len(head) >= 9 and head[8:9] == b"{":
        return "safetensors"
    if head[:1] in (b"{", b"["):
        return "json/text"
    if head and (0x80 <= head[0] <= 0x8f or head[0] in (0xde, 0xdf, 0xdc, 0xdd)):
        return "msgpack"
    try:
        head.decode("utf-8")
        return "text"
    except UnicodeDecodeError:
        return "binary (unknown)"


def files(model_dir):
    hr("(2) FILES")
    out = []
    for dp, _, fns in os.walk(model_dir):
        for f in sorted(fns):
            p = os.path.join(dp, f)
            fmt = sniff(p)
            out.append((p, fmt))
            print(f"   {os.path.relpath(p, model_dir):<45s} {os.path.getsize(p) / 1024**2:>9.1f} MB  {fmt}")
    return out


# -----------------------------------------------------------------------------
# (3) README
# -----------------------------------------------------------------------------
def readme(model_dir):
    hr("(3) README: install / usage")
    p = os.path.join(model_dir, "README.md")
    if not os.path.exists(p):
        print("   no README.md")
        return
    lines = open(p, encoding="utf-8", errors="replace").read().splitlines()
    in_code, shown = False, 0
    key = re.compile(r"pip |conda |import |from_pretrained|femr|jax|haiku|github|tutorial|version",
                     re.I)
    for i, l in enumerate(lines):
        if l.strip().startswith("```"):
            in_code = not in_code
            print("   " + l)
            continue
        if in_code or key.search(l):
            print(f"   {i + 1:>4d}: {l}")
            shown += 1
        if shown > 150:
            print("   ... (truncated)")
            break


# -----------------------------------------------------------------------------
# (4) dictionary
# -----------------------------------------------------------------------------
def summarize(obj, depth=0, max_depth=3, name="root"):
    pad = "   " + "  " * depth
    if isinstance(obj, dict):
        print(f"{pad}{name}: dict with {len(obj):,} keys")
        if depth < max_depth:
            for k in list(obj)[:12]:
                summarize(obj[k], depth + 1, max_depth, repr(k)[:40])
            if len(obj) > 12:
                print(f"{pad}  ... {len(obj) - 12:,} more keys")
    elif isinstance(obj, (list, tuple)):
        print(f"{pad}{name}: {type(obj).__name__} of {len(obj):,}"
              + (f" | first: {repr(obj[0])[:120]}" if len(obj) else ""))
        if len(obj) and isinstance(obj[0], (dict, list)) and depth < max_depth:
            summarize(obj[0], depth + 1, max_depth, "[0]")
    else:
        print(f"{pad}{name}: {type(obj).__name__} {repr(obj)[:120]}")


def all_strings(obj, out, limit=5_000_000):
    stack = [obj]
    while stack and len(out) < limit:
        o = stack.pop()
        if isinstance(o, str):
            out.append(o)
        elif isinstance(o, dict):
            stack.extend(o.keys())
            stack.extend(o.values())
        elif isinstance(o, (list, tuple)):
            stack.extend(o)
    return out


def dictionary(model_dir, fmts):
    hr("(4) DICTIONARY")
    cands = [p for p, f in fmts if "dictionary" in os.path.basename(p).lower()]
    if not cands:
        print("   no file named *dictionary*")
        return
    import msgpack
    for p in cands:
        fmt = dict(fmts)[p]
        print(f"   {os.path.relpath(p, model_dir)} ({fmt})")
        obj = None
        try:
            if fmt == "msgpack":
                with open(p, "rb") as fh:
                    obj = next(iter(msgpack.Unpacker(fh, raw=False, strict_map_key=False,
                                                     max_buffer_size=2**31 - 1)))
            elif fmt == "json/text":
                with open(p) as fh:
                    obj = json.load(fh)
            else:
                print("   format not parsed here (not unpickling); see README for the loader")
                continue
        except Exception as e:
            print(f"   could not parse: {type(e).__name__}: {e}")
            continue
        summarize(obj)
        s = all_strings(obj, [])
        codes = [x for x in s if "/" in x and len(x) < 80]
        pref = collections.Counter(c.split("/")[0] for c in codes)
        print(f"   strings with a 'PREFIX/' form: {len(codes):,} | top prefixes: "
              f"{dict(pref.most_common(12))}")
        for k in ["Race", "Gender", "Ethnicity"]:
            print(f"   {k}: {sorted(set(c for c in codes if c.startswith(k + '/')))[:10]}")
        cs = set(codes)
        for c in ["SNOMED/184099003", "SNOMED/3950001"] + list(CODES.values()) + DX:
            print(f"   [CHECK] {c:<18s} present: {c in cs}")
        print(f"   [CHECK] any ICD10CM codes: {any(c.startswith('ICD10CM/') for c in codes)}")


# -----------------------------------------------------------------------------
# (5) weights
# -----------------------------------------------------------------------------
def flax_ext(code, data):
    """flax.serialization msgpack ext: code 1 = ndarray (shape, dtype, buffer)."""
    import msgpack
    if code == 1:
        shape, dtype, _ = msgpack.unpackb(data, raw=False)
        return ("ndarray", tuple(shape), dtype)
    return ("ext", code, len(data))


def weights(model_dir, fmts):
    hr("(5) WEIGHTS")
    params = []                                   # (name, shape)
    for p, fmt in fmts:
        if "dictionary" in os.path.basename(p).lower() or os.path.getsize(p) < 1024**2:
            continue
        rel = os.path.relpath(p, model_dir)
        try:
            if fmt == "safetensors":
                from safetensors import safe_open
                with safe_open(p, "pt") as f:
                    params += [(k, tuple(f.get_slice(k).get_shape())) for k in f.keys()]
                print(f"   {rel}: safetensors (PyTorch-style)")
            elif fmt.startswith("zip"):
                import torch
                sd = torch.load(p, map_location="cpu", weights_only=True)
                sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
                params += [(k, tuple(v.shape)) for k, v in sd.items() if hasattr(v, "shape")]
                print(f"   {rel}: torch zip (PyTorch)")
            elif fmt == "msgpack":
                import msgpack
                with open(p, "rb") as fh:            # first object only (tolerates trailing data)
                    obj = next(iter(msgpack.Unpacker(fh, raw=False, ext_hook=flax_ext,
                                                     strict_map_key=False,
                                                     max_buffer_size=2**31 - 1)))

                def walk(o, path):
                    if isinstance(o, dict):
                        for k, v in o.items():
                            walk(v, f"{path}/{k}" if path else str(k))
                    elif isinstance(o, tuple) and o and o[0] == "ndarray":
                        params.append((path, o[1]))
                walk(obj, "")
                print(f"   {rel}: msgpack (flax / haiku param tree -> JAX model)")
            else:
                print(f"   {rel}: {fmt}, not inspected")
        except Exception as e:
            print(f"   {rel}: could not inspect ({type(e).__name__}: {e})")
    if params:
        import numpy as np
        n = sum(int(np.prod(s)) for _, s in params)
        print(f"   {len(params):,} tensors | {n / 1e6:.1f}M parameters")
        for k, s in params[:40]:
            print(f"      {k:<70s} {s}")
        if len(params) > 40:
            print(f"      ... {len(params) - 40} more")


# -----------------------------------------------------------------------------
# (6) femr 0.2.3 loaders + race-swap pair
# -----------------------------------------------------------------------------
def try_femr(model_dir):
    hr("(6) FEMR 0.2.3 LOADERS")
    try:
        import torch
        import femr.models.processor
        import femr.models.tokenizer
        import femr.models.transformer
        import meds
    except Exception as e:
        print(f"   femr 0.2.x not importable here: {e}")
        return False
    for d in [model_dir, os.path.join(model_dir, "model")]:
        if not os.path.isdir(d):
            continue
        print(f"   trying {d}")
        try:
            tok = femr.models.tokenizer.FEMRTokenizer.from_pretrained(d)
            model = femr.models.transformer.FEMRModel.from_pretrained(d).eval()
        except Exception as e:
            print(f"     failed: {type(e).__name__}: {str(e)[:300]}")
            continue
        print(f"     loaded {type(model).__name__} | "
              f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters")
        proc = femr.models.processor.FEMRBatchProcessor(tok)

        def patient(race):
            ev = [{"time": datetime.datetime(1960, 1, 1),
                   "measurements": [{"code": meds.birth_code}, {"code": CODES["female"]},
                                    {"code": race}]}]
            ev += [{"time": datetime.datetime(2012 + 2 * i, 3, 1), "measurements": [{"code": c}]}
                   for i, c in enumerate(DX)]
            return {"patient_id": 1, "events": ev}
        try:
            reps = {}
            for r in ["black", "white"]:
                batch = proc.collate([proc.convert_patient(patient(CODES[r]), tensor_type="pt")])
                with torch.no_grad():
                    _, res = model(**batch)
                reps[r] = res["representations"].float()
                print(f"     [RUN] race={r}: representations {tuple(reps[r].shape)}")
            dd = (reps["black"] - reps["white"]).norm(dim=-1) / reps["white"].norm(dim=-1)
            print(f"     [PAIR] relative |rep_B - rep_W| per token: {dd.numpy().round(4).tolist()}")
        except Exception:
            print("     loaded, but inference failed:")
            traceback.print_exc()
        print("     [MODULES]")
        for nm, m in model.named_modules():
            if nm and nm.count(".") <= 2:
                print(f"        {nm:<45s} {type(m).__name__}")
        return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default=f"{ROOT}/model/motor-t-base")
    args = ap.parse_args()
    env()
    fmts = files(args.model_dir)
    readme(args.model_dir)
    dictionary(args.model_dir, fmts)
    weights(args.model_dir, fmts)
    ok = try_femr(args.model_dir)
    hr("SUMMARY")
    print("   femr 0.2.3 (current env) can load and run MOTOR: " + ("YES" if ok else "NO"))
    if not ok:
        print("   -> paste sections (2), (3) and (5): they show which femr version / framework "
              "MOTOR needs (PyTorch vs JAX)")


if __name__ == "__main__":
    main()
