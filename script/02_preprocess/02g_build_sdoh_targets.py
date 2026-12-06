#!/usr/bin/env python
# =============================================================================
# 02g. SDOH targets for every person of the outcome cohorts, built ONCE  [CPU]
#      (formerly sdoh_probe/01_build_sdoh_targets.py; moved to preprocess, unchanged otherwise)
#     Definitions copied unchanged from Ruofan's probe_sdoh.py (build_targets), which rebuilt
#     them in every run; 04_cv_probes.py (SDOH probes) and steering_probes/steering_probe.py read this file.
#
#   education      ordinal 0-4, highest reported (<HS, HS/GED, some college/associate,
#                  bachelor's, graduate/professional)          sdoh_education / EDUCATION_LEVEL
#   adi            Area Deprivation Index, national percentile 1-100 (higher = more deprived)
#                                                              geocode_adi / ADI_NATRANK
#   svi_*          CDC SVI percentile 0-1 of the home census tract (-999 = missing)
#                  svi_ses / svi_household / svi_minority / svi_housing / svi_overall
#                                                              geocode_svi / RPL_THEME1-4, RPL_THEMES
#   current_smoker tobacco "Yes" at the encounter closest to 2017-01-01 (earlier preferred)
#   alcohol_use    alcohol "Yes" at the encounter closest to 2017-01-01 (earlier preferred)
#                                                              substance_use
#   food_insecure  any "High Risk" food-insecurity screen       sdoh_food / LevelOfConcern
#   ADI and SVI are AREA-level, not person-level.
#
# Input : {ROOT}/disease_data/{name}/{name}_cohort.parquet (person_id, race), PMBB 2026-4.0 phenotype files
# Output: {ROOT}/disease_data/sdoh_targets.parquet   person_id (str) + one column per target
#         PERSON-LEVEL: keep on the server. The log prints only counts and means by cohort x race.
#
# Usage (CPU, a few minutes; substance_use is large):
#   python 02g_build_sdoh_targets.py
# =============================================================================
import argparse
import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
PHENO_PREFIX = os.environ.get("EHR_PHENO_PREFIX", os.path.join(ROOT, "data", "phenotype") + os.sep)  # phenotype files = prefix + name + ".txt"
PHENO = PHENO_PREFIX
INDEX = pd.Timestamp("2017-01-01")
NAMES = ["ckd", "t2d", "cihd", "hypothyroidism"]
BLACK = "Black or African American"
TARGETS = ["education", "adi", "svi_ses", "svi_household", "svi_minority", "svi_housing", "svi_overall",
           "current_smoker", "alcohol_use", "food_insecure"]


# ----------------------------------------------------------------------------- copied from probe_sdoh.py
def read(name, usecols=None):
    f = PHENO + name + ".txt"
    sep = "\t" if "\t" in open(f).readline() else ","
    return pd.read_csv(f, sep=sep, dtype=str, usecols=usecols, low_memory=False)


def edu_level(s):
    s = str(s).lower()
    if re.search(r"doctor|professional|master", s):
        return 4
    if "bachelor" in s:
        return 3
    if re.search(r"associate|some college", s):
        return 2
    if re.search(r"12th|high school|ged", s):
        return 1
    if re.search(r"\d+(st|nd|rd|th) grade|kindergarten|no school|nursery|elementary", s):
        return 0
    return np.nan


def closest_to_index(df, col, mapping):
    """Value of `col` at the encounter closest to INDEX (earlier encounters preferred)."""
    d = df[["person_id", "date", col]].copy()
    d["v"] = d[col].map(mapping)
    d = d.dropna(subset=["v", "date"])
    days = (d["date"] - INDEX).dt.days
    d["key"] = np.where(days <= 0, -days, days + 100000)
    return d.sort_values("key").drop_duplicates("person_id").set_index("person_id")["v"]


def build_targets(person_ids):
    T = pd.DataFrame(index=pd.Index(person_ids, name="person_id"))
    e = read("sdoh_education")
    e["lvl"] = e["EDUCATION_LEVEL"].map(edu_level)
    T["education"] = e.groupby("person_id")["lvl"].max()
    a = read("geocode_adi")
    T["adi"] = pd.to_numeric(a.set_index("person_id")["ADI_NATRANK"], errors="coerce")
    s = read("geocode_svi").set_index("person_id")
    for col, name in [("RPL_THEME1", "svi_ses"), ("RPL_THEME2", "svi_household"), ("RPL_THEME3", "svi_minority"),
                      ("RPL_THEME4", "svi_housing"), ("RPL_THEMES", "svi_overall")]:
        v = pd.to_numeric(s[col], errors="coerce")
        T[name] = v.where(v >= 0)
    u = read("substance_use", usecols=["person_id", "ENCOUNTER_DATE", "TOBACCO_USER", "ALCOHOL_USE"])
    u = u[u["person_id"].isin(set(person_ids))]
    u["date"] = pd.to_datetime(u["ENCOUNTER_DATE"], errors="coerce")
    T["current_smoker"] = closest_to_index(u, "TOBACCO_USER", {"Yes": 1.0, "Never": 0.0, "Quit": 0.0, "Passive": 0.0})
    T["alcohol_use"] = closest_to_index(u, "ALCOHOL_USE", {"Yes": 1.0, "No": 0.0, "Not Currently": 0.0, "Never": 0.0})
    fd = read("sdoh_food")
    fd["v"] = fd["LevelOfConcern"].map({"High Risk": 1.0, "Low Risk": 0.0})
    T["food_insecure"] = fd.dropna(subset=["v"]).groupby("person_id")["v"].max()
    return T
# -----------------------------------------------------------------------------


def main():
    global PHENO
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--names", nargs="+", default=NAMES)
    ap.add_argument("--pheno", default=PHENO, help="prefix of the phenotype files (prefix + name + .txt)")
    ap.add_argument("--out", default=None, help="default: {root}/disease_data/sdoh_targets.parquet")
    args = ap.parse_args()
    PHENO = args.pheno
    out = args.out or f"{args.root}/disease_data/sdoh_targets.parquet"

    cohorts = {n: pd.read_parquet(f"{args.root}/disease_data/{n}/{n}_cohort.parquet", columns=["person_id", "race"])
               for n in args.names}
    persons = sorted({str(p) for c in cohorts.values() for p in c["person_id"].astype(str)})
    print(f"[PERSONS] {len(persons):,} unique persons across {args.names}", flush=True)
    T = build_targets(np.array(persons))
    assert list(T.columns) == TARGETS, list(T.columns)
    T.reset_index().to_parquet(out, index=False)
    print(f"[SAVED] {out} ({len(T):,} rows) -- person-level, keep on the server", flush=True)

    pd.set_option("display.width", 250, "display.max_columns", 30)
    rows = []
    for n, c in cohorts.items():
        t = T.reindex(c["person_id"].astype(str).to_numpy())
        for g, m in [("Black", (c["race"] == BLACK).to_numpy()), ("White", (c["race"] != BLACK).to_numpy())]:
            for col in TARGETS:
                y = t[col].to_numpy(dtype=float)[m]
                ok = ~np.isnan(y)
                rows.append({"outcome": n, "group": g, "target": col, "n_group": int(m.sum()),
                             "n_known": int(ok.sum()), "true_mean": float(y[ok].mean()) if ok.any() else np.nan})
    cov = pd.DataFrame(rows)
    print("\n[COVERAGE] persons with a known value / true mean, by cohort x race")
    print(cov.pivot_table(index=["outcome", "target"], columns="group", values=["n_known", "true_mean"])
          .round(3).to_string())


if __name__ == "__main__":
    main()
