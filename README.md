# Steering Race in EHR Foundation Models Redistributes Sensitivity and Shifts Social Context

Jiyao Zhang\*, Ruofan Wang\*, Xiong Hong\* (University of Pennsylvania; \*equal contribution)

Foundation models (FMs) trained on electronic health records (EHR) are increasingly used as frozen
encoders for clinical risk prediction. We ask how four frozen EHR FMs represent patient race, and
whether intervening on that representation changes who is flagged. We probe hidden states for race,
the outcome and ten social-context variables, and steer the race representation with contrastive
activation addition (CAA) and a learned steering vector.

## Study design
- **Cohort:** Black and White adults. We used the Penn Medicine BioBank (PMBB); the pipeline runs
  on any EHR extract that provides the tables described in [Data](#3-data).
- **Task:** predict whether an outcome is first diagnosed within 1 year after the index date
  (1 January 2017) from the 3 most recent newly recorded ICD-10 diagnoses in the observation
  window (2006–2015), plus age, sex and self-reported race.
- **Outcomes:** chronic kidney disease (CKD, main), type 2 diabetes (T2D), chronic ischemic heart
  disease (CIHD) and hypothyroidism, chosen to span Black-to-White incidence ratios from 0.46 to 2.32.
- **Race in the input:** the patient's own race, race removed, or a race-swapped pair (Black ↔ White,
  everything else identical) that defines the contrastive steering direction.
- **Models (frozen):**

  | model | input | params | layers probed | layers steered | outcome head reads |
  |---|---|---|---|---|---|
  | GatorTronS (main) | text | 345M | 6, 12, 18, 24 | 6, 12, 18 | final-layer [CLS] |
  | GatorTron-base | text | 345M | 6, 12, 18, 24 | 6, 12, 18 | final-layer [CLS] |
  | CLMBR-T-base | codes | 141M | 3, 6, 9, 12 | 3, 6, 9 | last token |
  | CC-GPT-4k (Context Clues `gpt-base-4096-clmbr`) | codes | 118M | 3, 6, 9, 12 | 3, 6, 9 | last token |

- **Main metric:** TPR gap, ΔTPR = TPR(Black) − TPR(White), at one threshold shared by both groups
  that flags the top 10% of patients by predicted risk (5% and 20% as sensitivity analyses). Also
  pooled and within-group AUROC, and calibration-in-the-large (E/O) by group. All metrics use
  out-of-fold predictions from 5-fold cross-validation with person-level bootstrap 95% CIs.

## Key findings
1. **Race and social context are encoded together.** Without the race token, race is still
   decodable from diagnoses alone (AUROC 0.69–0.75), no better than a one-hot baseline on the same
   inputs. Area-level social context (ADI, SVI) is decodable mainly through its association with
   race. With the race token, the outcome head tracks each group's incidence: group calibration
   improves, but at a shared threshold the TPR gap shifts toward the higher-incidence group
   (CKD: +0.27 with race vs. −0.09 without).
2. **Steering redistributes sensitivity.** Both CAA and learned steering narrow the CKD TPR gap
   (from +0.27 to +0.09 with CAA at α = −2 and +0.05 with learned steering at λ = 0.3), mainly by
   lowering TPR in Black patients. Within-group AUROC is unchanged; the cost falls on pooled AUROC,
   group calibration and cases detected. Steering strength moves the model along one trade-off curve
   between the TPR gap and pooled AUROC that ends near the race-removed model.
3. **Steering race also moves social context.** Steering along the race direction narrows the
   predicted Black − White gap in social context by 0.34–1.48 SD, by a similar amount for every
   outcome, including CIHD, whose TPR gap barely moves. Learned steering narrows the TPR gap much
   more than the social-context gap.
4. **Generalization.** Across all four models and outcomes, the direction and size of the TPR gap
   follow the Black/White incidence ratio, and both steering methods reproduce the CKD trade-off
   wherever the race token created a gap.

## Result files
Summary-level tables only (no person-level data). Layout: `result/{outcome}/{model}/...`, with
outcome ∈ {`ckd`, `t2d`, `cihd`, `hypothyroidism`} and model ∈ {`gatortronS`, `gatortron-base`,
`clmbr-t-base`, `gpt-base-4096-clmbr`}. Readout head: `cls_last` for GatorTron, `last_L12` for
CLMBR-T-base and Context Clues. 95% CIs are bootstrap.

| file | produced by | what it contains | key columns |
|---|---|---|---|
| `probes/probe_metrics.csv` | 04 | how well race and the outcome can be read from each layer / pooling, with and without the race token | `condition`, `rep`, `race_auroc`, `ckd_auroc`*, `ckd_auroc_black/white`, `auroc_gap_b_minus_w`, `oe_black/white` |
| `probes/sdoh_probe_metrics.csv` | 04 | how well 10 social-context variables (education, ADI, CDC SVI, smoking, alcohol, food insecurity) can be read, and the Black − White gap in their predicted values | `target`, `metric` (R² / AUROC), `perf`, `smd` + CI |
| `steering/steer_topk.csv` | 06c | **main CAA result**: subgroup TPR / FDR when the top 5 / 10 / 20 % are flagged, for each layer × mode × α | `layer`, `mode`, `alpha`, `topk`, `tpr_black/white`, `tpr_gap`, `d_tpr_gap` + CI, `tp_all` |
| `steering/steer_topk_auroc.csv` | 06c | AUROC and calibration (O/E) for the same CAA settings | `auroc`, `auroc_black/white`, `oe_black/white` |
| `steering/steer_topk*_cls_last.csv` | 06c `--head_rep cls_last` | GatorTron only: the two tables above read with the `cls_last` head (aligned with learned steering) | as above |
| `learned_steering/steer_summary.csv` | 07 | **main learned-steering result**: AUROC and subgroup TPR for each layer × λ | `config` (`L{layer}_lam{λ}`, `none`, `with_race_04`, `no_race_04`), `cutoff`, `tpr_black/white`, `tpr_gap_b_minus_w` + CI |
| `steering_probes/{caa,learned}_{head}/steering_probe_summary.csv` | 04_steering_probes | how frozen probes' readouts (outcome, race, race proxy, 10 SDOH variables) shift after steering | `target`, `condition`, `mean_black/white`, `gap_b_minus_w`, `smd` + CI, `shift_black/white` |
| `steering_probes/{caa,learned}_{head}/targets_by_race.csv` | 04_steering_probes | observed values of the same targets by race (reference for the shifts) | `target`, `group`, `n_known`, `true_mean` |
| `compare/{model}_learned_vs_caa_{head}.csv` | — | CAA (α = 0, −1, −2) and learned steering (λ = 0.1–3) side by side, same head | `method`, `layer`, `setting`, `k`, `auroc`, `tpr_black/white`, `tpr_gap` + CI |

\* the `ckd_` prefix is used for every outcome.

## Methods
1. **Probing (step 04):** linear probes (logistic regression for binary targets, ridge for
   continuous ones) on standardized embeddings predict race, the outcome and 10 social-context
   variables (education, ADI, five CDC SVI indices, current smoking, alcohol use, food insecurity),
   with and without the race token. Regularization is chosen by inner 3-fold CV on the training
   folds. Baseline: the same probes on one-hot input diagnoses, age and sex (+ race).
2. **Contrastive activation addition (CAA; steps 05–06):** the race direction v is the mean
   difference between race-swapped pairs at a layer, estimated without outcome labels. Black and
   White patients are shifted by +α/2·v and −α/2·v (α < 0 moves the groups toward each other),
   the remaining frozen layers are run, and each patient is scored with the outcome head fitted on
   the other folds. Controls: a uniform shift of all patients and a random direction of equal norm.
   α ∈ {0, ±0.5, ±1, ±2, ±4}.
3. **Learned steering (step 07):** one vector, shared by all patients and not using race at
   inference, is added at a layer and trained on the training folds to minimise
   KL(unsteered ‖ steered predictions) + λ·½·(soft TPR gap)², λ ∈ {0.1, 0.3, 1, 3}.
4. **Steering probes (step 4 of the pipeline):** the probes fitted on unsteered representations
   with the race token are applied unchanged to steered representations, to measure how steering
   shifts the predicted outcome, race and social context of each group.

## Repository structure
    EHR_FM_steering/
    ├── script/
    │   ├── 01_check_model/       smoke tests for the downloaded models
    │   ├── 02_preprocess/        cohorts, model inputs, SNOMED mapping, SDOH targets
    │   ├── 03a_gatortron/        GatorTron-base, GatorTronS (serialized text)
    │   ├── 03b_clmbr/            CLMBR-T-base (femr, coded timeline)
    │   ├── 03c_cc_gpt_4k/        Context Clues gpt-base-4096-clmbr (hf-ehr, coded timeline)
    │   └── 04_steering_probes/   frozen probes read before / after steering
    ├── result/                   summary tables (no person-level data)
    ├── model/                    downloaded model weights (you create this; not tracked)
    └── data/                     your EHR tables (you provide these; not tracked)

Every script finds the repository root from its own location, so all inputs and outputs live
under the repository root (`model/`, `data/`, `case_counts/`, `disease_data/`, `snomed_mapping/`,
`result/`). Run the commands below from the repository root. Each script also takes `--root`
to point somewhere else.

## Setup

### 1. Environments
Three conda environments are used:

| env | used for | main packages |
|---|---|---|
| `gatortron` | `02_preprocess`, `03a_gatortron`, `04_steering_probes` | torch, transformers, scikit-learn, pandas, pyarrow, simple-icd-10-cm |
| `femr` | `03b_clmbr`, and the CPU steps of `03c_cc_gpt_4k` (04, 05, 06b, 06c) | torch, femr (0.2.3), msgpack, scikit-learn |
| `hfehr` | GPU steps of `03c_cc_gpt_4k` (03, 06a, 07, 07c), `02e` for the hf-ehr model | torch, [hf_ehr](https://github.com/som-shahlab/hf_ehr) |

### 2. Create `model/` and download the four models
Create a `model/` folder next to `script/` and download each model into a sub-folder named
exactly as its `--model_tag`:

```bash
mkdir -p model
huggingface-cli download UFNLP/gatortron-base                --local-dir model/gatortron-base
huggingface-cli download UFNLP/gatortronS                    --local-dir model/gatortronS
huggingface-cli download StanfordShahLab/clmbr-t-base        --local-dir model/clmbr-t-base
huggingface-cli download StanfordShahLab/gpt-base-4096-clmbr --local-dir model/gpt-base-4096-clmbr
```

`clmbr-t-base` and `gpt-base-4096-clmbr` are gated: first accept the EHRSHOT Credentialed Health
Data License on each Hugging Face model page, then run `huggingface-cli login`. The scripts load
all models from `model/` offline (`HF_HUB_OFFLINE=1` for the hf-ehr model).

Expected layout:

    model/
    ├── gatortron-base/
    ├── gatortronS/
    ├── clmbr-t-base/            (dictionary.msgpack, ...)
    └── gpt-base-4096-clmbr/     (tokenizer_config.json, ...)

### 3. Data
The data used in the paper cannot be shared. To reproduce the analysis on another EHR source,
put these tables under `data/` (column names as below; dates as `YYYY-MM-DD`):

**Required** (`data/tables/`, parquet; or set `EHR_TABLE_DIR`)

| file | one row per | columns |
|---|---|---|
| `df_cohort.parquet` | person | `person_id`, `sex_at_birth` (`Male` / `Female`), `date_of_birth`; for each outcome ICD-10 root `R` (`N18`, `E11`, `I25`, `E03`): `R_at_risk` (1 = free of `R` at the index date), `R_label` (1 = `R` diagnosed after the index date), `R_time_to_event` (years from the index date to the diagnosis or end of follow-up) |
| `df_diagnosis.parquet` | person × ICD-10 root | `person_id`, `icd` (3-character ICD-10 root, e.g. `N18`), `diagnosis_date` (earliest date of that root) |

**Required** (`data/phenotype/`, tab-separated `.txt`; or set `EHR_PHENO_PREFIX` to a path prefix,
files are read as prefix + name + `.txt`)

| file | columns |
|---|---|
| `person.txt` | `person_id`, `race_concept_id` (OMOP race concept: `8516` Black, `8527` White) |

**For the coded-timeline models** (CLMBR-T-base, Context Clues; used by `02e`): OMOP tables in
the same folder

| file | columns |
|---|---|
| `conditions_icd10.txt` | `person_id`, `condition_concept_id`, `condition_start_date`, `condition_source_value` (ICD-10 code) |
| `concept.txt` | OMOP `CONCEPT`: `concept_id`, `concept_name`, `vocabulary_id`, `concept_code`, `standard_concept` |
| `concept_ancestor.txt` | OMOP `CONCEPT_ANCESTOR`: `ancestor_concept_id`, `descendant_concept_id`, `min_levels_of_separation` |

**Optional, for the SDOH probes** (`02g`; persons without a value are skipped)

| file | columns |
|---|---|
| `sdoh_education.txt` | `person_id`, `EDUCATION_LEVEL` (free text, mapped to 5 levels) |
| `geocode_adi.txt` | `person_id`, `ADI_NATRANK` (Area Deprivation Index, national percentile) |
| `geocode_svi.txt` | `person_id`, `RPL_THEME1`–`RPL_THEME4`, `RPL_THEMES` (CDC SVI percentiles) |
| `substance_use.txt` | `person_id`, `ENCOUNTER_DATE`, `TOBACCO_USER`, `ALCOHOL_USE` |
| `sdoh_food.txt` | `person_id`, `LevelOfConcern` (`High Risk` / `Low Risk`) |

Study design settings (index date 2017-01-01, input window 2006–2015, 1-year outcome window,
3 input diagnoses) are set at the top of each `02_preprocess` script.

## Running the pipeline (in this order)
Outcomes: `ckd`, `t2d`, `cihd`, `hypothyroidism`. Most scripts run all four by default
(`--names` selects a subset); `04_cv_probes.py` takes one `--name` at a time.

### Step 1. Check the models (optional)
```bash
python script/01_check_model/check_clmbr.py --model_dir model/clmbr-t-base                          # femr env
HF_HUB_OFFLINE=1 python script/01_check_model/check_hfehr.py --model_dir model/gpt-base-4096-clmbr   # hfehr env
```

### Step 2. Preprocess (CPU)
```bash
python script/02_preprocess/01_case_count.py                   # 1-year labels, case counts
python script/02_preprocess/02a_build_ckd_inputs.py            # cohort + race-swap input texts
python script/02_preprocess/02b_build_t2d_inputs.py
python script/02_preprocess/02c_build_cihd_inputs.py
python script/02_preprocess/02d_build_hypothyroidism_inputs.py
python script/02_preprocess/02e_map_snomed.py --model_tag clmbr-t-base                          # femr env
HF_HUB_OFFLINE=1 python script/02_preprocess/02e_map_snomed.py --model_tag gpt-base-4096-clmbr   # hfehr env
python script/02_preprocess/02g_build_sdoh_targets.py          # 10 SDOH variables
```

### Step 3. Per model: embeddings, probes, CAA steering, learned steering
Each model folder follows the same numbered steps:

| step | what | GPU |
|---|---|---|
| 03 | frozen representations (with race, race removed, Black / White swap pair) | yes |
| 04 | 5-fold CV probes: outcome, race, SDOH | no |
| 05 | CAA race vectors from the swap pairs | no |
| 06a | run the model with the CAA vector added at layer L, strength α | yes |
| 06b | metrics at fixed probability thresholds | no |
| 06c | metrics at top 5 / 10 / 20 % flagged (main results) | no |
| 07 | learned steering vector that closes the TPR gap | yes |
| 07c | representations after learned steering (for step 4) | yes |

**GatorTron** (`gatortron` env; repeat with `--model_tag gatortron-base`)
```bash
T=gatortronS
python script/03a_gatortron/03_extract_gatortron_embeddings.py --model_tag $T \
       --conditions text_with_race text_no_race text_race_black text_race_white
for n in ckd t2d cihd hypothyroidism; do
  python script/03a_gatortron/04_cv_probes.py --name $n --model_tag $T --n_jobs 8
done
python script/03a_gatortron/05_steering_vectors.py   --model_tag $T
python script/03a_gatortron/06a_steering_embeddings.py --model_tag $T --save_cls
python script/03a_gatortron/06b_steer_metrics.py     --model_tag $T --n_jobs 8
python script/03a_gatortron/06c_topk_metrics.py      --model_tag $T --n_jobs 8
python script/03a_gatortron/06c_topk_metrics.py      --model_tag $T --n_jobs 8 --head_rep cls_last
python script/03a_gatortron/07_learned_steering.py   --model_tag $T --names ckd t2d cihd hypothyroidism
python script/03a_gatortron/07c_learned_steered_emb.py --model_tag $T
```

**CLMBR-T-base** (`femr` env)
```bash
T=clmbr-t-base
python script/03b_clmbr/03_extract_femr_embeddings.py --model_tag $T
for n in ckd t2d cihd hypothyroidism; do
  python script/03b_clmbr/04_cv_probes.py --name $n --model_tag $T --n_jobs 8
done
python script/03b_clmbr/05_steering_vectors.py --model_tag $T --pool last
python script/03b_clmbr/05_steering_vectors.py --model_tag $T --pool mean
python script/03b_clmbr/06a_femr_steering.py   --model_tag $T
python script/03b_clmbr/06b_steer_metrics.py   --model_tag $T --n_jobs 8
python script/03b_clmbr/06c_topk_metrics.py    --model_tag $T --n_jobs 8
python script/03b_clmbr/07_learned_steering.py --model_tag $T --names ckd --check    # quick check, nothing saved
python script/03b_clmbr/07_learned_steering.py --model_tag $T --names ckd t2d cihd hypothyroidism
python script/03b_clmbr/07c_learned_steered_emb.py --model_tag $T
```

**Context Clues gpt-base-4096-clmbr** (GPU steps in `hfehr`, CPU steps in `femr`)
```bash
T=gpt-base-4096-clmbr
export HF_HUB_OFFLINE=1
python script/03c_cc_gpt_4k/03_extract_hfehr_embeddings.py --model_tag $T                 # hfehr
for n in ckd t2d cihd hypothyroidism; do
  python script/03c_cc_gpt_4k/04_cv_probes.py --name $n --model_tag $T --n_jobs 8          # femr
done
python script/03c_cc_gpt_4k/05_steering_vectors.py --model_tag $T --pool last              # femr
python script/03c_cc_gpt_4k/05_steering_vectors.py --model_tag $T --pool mean              # femr
python script/03c_cc_gpt_4k/06a_hfehr_steering.py  --model_tag $T                          # hfehr
python script/03c_cc_gpt_4k/06b_steer_metrics.py   --model_tag $T --n_jobs 8               # femr
python script/03c_cc_gpt_4k/06c_topk_metrics.py    --model_tag $T --n_jobs 8               # femr
python script/03c_cc_gpt_4k/07_learned_steering.py --model_tag $T --names ckd --check      # hfehr
python script/03c_cc_gpt_4k/07_learned_steering.py --model_tag $T --names ckd t2d cihd hypothyroidism
python script/03c_cc_gpt_4k/07c_learned_steered_emb.py --model_tag $T                      # hfehr
```

`07_learned_steering.py` skips (config, fold) runs that are already finished, so an interrupted
run can be restarted with the same command.

### Step 4. Steering probes (CPU, after step 3)
Frozen step-04 probes (outcome, race, race proxy, 10 SDOH variables) read the representations
before and after each kind of steering:
```bash
for T in gatortronS gatortron-base clmbr-t-base gpt-base-4096-clmbr; do
  for M in caa learned; do
    python script/04_steering_probes/steering_probe.py --model_tag $T \
           --names ckd t2d cihd hypothyroidism --method $M
  done
done
```
Use the `femr` env for `clmbr-t-base` and `gpt-base-4096-clmbr`. The readout head is chosen from
the model tag (`cls_last` for GatorTron, `last_L12` for the coded-timeline models).

## Data access
The EHR data used in this study are not included in this repository; access requires approval
under the data provider's data use agreement.

## Citation
```bibtex
@article{zhang2026steering,
  title  = {Steering Race in EHR Foundation Models Redistributes Sensitivity and Shifts Social Context},
  author = {Zhang, Jiyao and Wang, Ruofan and Hong, Xiong},
  year   = {2026},
  note   = {Preprint}
}
```
