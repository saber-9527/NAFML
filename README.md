# NAFML: Non-additive Flux Machine Learning Predicts Antibiotic Synergy in E. coli

A workflow for predicting **antibiotic combination synergy in _E. coli_ (K-12, iJO1366)** from the pathogen's metabolic response to drug perturbation, built on **genome-scale metabolic modelling (linear L1-MOMA)** and **machine learning**.

Starting from 106 single-drug gene-fitness profiles, NAFML synthesizes combination perturbation profiles under the conservative averaging rule (R4), constrains the iJO1366 GEM and solves the perturbed steady state by linear (L1-norm) MOMA, and derives **non-additive flux features** (combination perturbation minus the two single-drug perturbations). A nested-cross-validated classifier over the top 580 reactions predicts combination synergy, and every prediction can be attributed to specific reactions and pathways via TreeSHAP. On 411 experimentally labelled pairs the frozen XGBoost model reaches a pooled out-of-fold **ROC-AUC of 0.798** (PR-AUC 0.719, MCC 0.412, accuracy 0.720), above an ECFP4 molecular-fingerprint baseline (0.713) trained on the same labels. Prospective testing of 30 designed combinations plus one positive control confirmed **11 synergistic pairs** (3.1–400-fold MIC reduction).

> **Sign convention: `score < 0` = synergy, `score > 0` = antagonism.** Verified against the source paper's `Interacion sign` column (n = 381).

## Pipeline overview

```
Single-drug gene-fitness profiles (106 drugs; ECK → b-number mapping)
    │
    ▼
┌──────────────────────────────────────────────────────┐
│ Combination rule R4 (conservative averaging)         │
│   same direction → mean; opposite direction → min    │
│   C(106,2) = 5,565 combined perturbation profiles    │
└──────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────┐
│ 01_flux_simulation     iJO1366 + linear L1-MOMA      │
│   sigmoid activity [0.5,1.0] → GPR → directional     │
│   bounds → pFBA reference → L1-MOMA                  │
│   5,672 conditions: 5,565 pairs + 106 singles + 1 WT │
└──────────────────────────────────────────────────────┘
    │  Per condition: 2,583-dim steady-state flux vector
    ▼
┌──────────────────────────────────────────────────────┐
│ Feature construction (model_benchmark)               │
│   na_r = ΔAB_r − ΔA_r − ΔB_r   (Δ = v − v_ref)       │
│   411 × 2,583 labelled feature matrix                │
│   fold-wise: zero-variance → frequency → row L1 →    │
│   ANOVA F ranking → Top-K = 580                      │
└──────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────┐
│ 03_model_training      Nested CV + frozen model      │
│   LR / RF / XGB / SVM; outer 5-fold × 5 reps,        │
│   inner 5-fold; frozen XGB (K=580)                   │
└──────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────┐
│ 04_model_evaluation    ROC/PR-AUC, MCC, DeLong,      │
│   paired bootstrap, BH-FDR; TreeSHAP attribution;    │
│   ECFP4 fingerprint baseline                         │
└──────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────┐
│ 05_wetlab_selection    Rank all 5,565 pairs →        │
│   literature audit (flag only) → availability →      │
│   30 designed combinations + 1 positive control      │
└──────────────────────────────────────────────────────┘
    │
    ▼
Wet-lab MIC-fold assay → 11/30 synergistic (3.1–400-fold MIC reduction)
```

## Repository layout

```
├── 01_flux_simulation/       # GEM constraint + L1-MOMA flux simulation
│   ├── flux_ml_pipeline.py        # fitness → sigmoid activity → GPR → bounds → MOMA
│   ├── run_moma_5154.py           # Batch combination MOMA (300 combos/batch, OOM-safe)
│   ├── single_drug_moma.py        # Single-drug MOMA (106 profiles, cached for reuse)
│   ├── gene_rules.py              # R1–R4 combination rules (R4 = current / conservative averaging)
│   └── run_labeled_rules_moma.py  # Rule-sensitivity flux runs (411 labelled pairs × rules)
├── 03_model_training/        # Frozen model + prediction
│   └── predict_all_frozen.py      # Score the prediction space with the frozen model
├── 04_model_evaluation/      # Interpretability and structural baseline
│   ├── run_shap_attribution.py    # Exact TreeSHAP reaction/subsystem attribution
│   └── train_ecfp4or_xgb.py       # ECFP4-OR fingerprint baseline (same 411 pairs)
├── 05_wetlab_selection/      # Candidate audit + panel design
│   ├── litcheck31.py              # Literature audit of top candidates (flag only)
│   ├── score_wetlab30.py          # Rescore the designed panel with the frozen model
│   └── build_v6_design.py         # Final panel design (availability + mechanism coverage)
├── 06_utils/                 # Utilities
│   ├── xlsx_to_csv.py             # _FLUX.xlsx → _FLUX.csv
│   └── run_moma_loop.ps1          # Batch loop script (OOM-safe restart, Windows)
├── model_benchmark/          # Benchmarking suite (nested CV, rule and representation comparisons)
│   ├── scripts/
│   │   ├── build_features.py      # Fold-wise preprocessing + Top-K feature blocks
│   │   ├── run_benchmark.py       # Rule × classifier benchmark on shared folds
│   │   ├── run_k_sensitivity.py   # Feature-count sweep (K = 30–900)
│   │   └── paired_statistics.py   # DeLong / paired bootstrap / BH-FDR
│   ├── rule_comparison_4models/   # R1–R4 × LR/RF/XGB/SVM on identical nested-CV folds
│   ├── representation_comparison/ # v / Δ / na / cat representations at K=580
│   ├── final_model_selection/     # Outer 5×5 / inner 5-fold; K + classifier selection
│   ├── final_model_freeze/        # Freeze XGB (K=580) on all 411 labelled pairs
│   ├── configs/                   # Reaction index, split config, legacy feature list
│   ├── splits/                    # Pair-stratified and drug-disjoint fold definitions
│   └── features/                  # Rebuilt feature blocks (.npz, git-ignored)
├── models/                   # Frozen artifacts
│   ├── FINAL_MODEL.joblib         # Frozen XGB (K=580) + column indices + hyperparameters
│   ├── final_feature_list.csv     # The 580 selected reaction IDs (ranked)
│   ├── reaction_index.json        # Canonical 2,583-reaction order
│   ├── final_model_config.json    # Full config, seeds, provenance, checksums
│   └── iJO1366.json               # E. coli K-12 metabolic model
├── notebooks/                # Core Jupyter notebook (merge_new_combo_genes.ipynb, the R4 rule)
└── data/                     # Bundled inputs and data directory (see below)
```

## Environment & dependencies

Python 3.11 + Miniforge. Core dependencies are listed in `requirements.txt` (cobra, numpy, pandas, scipy, scikit-learn, xgboost, joblib, openpyxl, rdkit, matplotlib).

The MOMA variant used here is linear (L1 norm), i.e. a linear program, solved by GLPK (COBRApy's default). It has been verified bit-identical to Gurobi on production outputs (max |Δflux| = 0 over all 2,583 reactions).

| Solver             | Purpose                                                        |
| ------------------ | -------------------------------------------------------------- |
| **GLPK** (default) | LP solving for linear L1-MOMA; verified equivalent to Gurobi   |
| Gurobi (optional)  | Alternative LP solver; requires commercial/academic license    |

```
conda env create -f environment.yml   # or: pip install -r requirements.txt
conda activate ecoli-synergy
```

## Usage

### 1. Data preparation

All scripts resolve inputs as `<repo>/data/...`, i.e. `../data/` relative to the script directories.

Bundled in this repository:

* `data/411_51drugs_smiles.csv` — SMILES of the 51 training drugs (fingerprint baseline)
* `data/reaction_subsystem_mapping.csv` — reaction → iJO1366 subsystem map (SHAP aggregation)
* `data/ext_157_nonadd_raw.npz` — 157-pair external non-additive block
* `data/wetlab/` — designed panels, model scores and literature-audit tables (8 CSVs)

Obtained separately and placed under `data/`:

* Single-drug gene-fitness CSVs (`single-moma-input/`, 106 profiles) and the `ECK.csv` mapping table (ECK → b-number; a mapping table, not a fitness profile, excluded from combination building)
* Combination gene-fitness profiles (`gene_combo-2/`)
* MOMA flux results (`continuous_bounded_moma_single/`, `continuous_bounded_moma_all/`)
* Training labels `metadata_merged.csv` (411 pairs; `label = 1` = synergy)
* Source literature table `1-ecoli.xlsx` (Brochado et al., _Nature_ 2018, supplementary) for sign verification

### 2. Flux simulation

```
# Single-drug MOMA (106 profiles; solved once and cached for all combinations)
python 01_flux_simulation/single_drug_moma.py

# Batch combination MOMA (300/batch; use the PS1 loop on Windows to avoid OOM)
python 01_flux_simulation/run_moma_5154.py
./06_utils/run_moma_loop.ps1        # PowerShell
```

### 3. Combination rules & feature matrix

The R4 conservative averaging rule is implemented in `combine_genes`
(`notebooks/merge_new_combo_genes.ipynb`): same-direction responses take the mean,
opposite-direction responses take the minimum.

```
python model_benchmark/scripts/build_features.py                    # non-additive matrix + fold-wise blocks
python model_benchmark/rule_comparison_4models/scripts/run_rule_comparison.py   # R1–R4 comparison (Supporting Information Table 1)
python model_benchmark/representation_comparison/scripts/build_representations.py
python model_benchmark/representation_comparison/scripts/run_representation_comparison.py
```

### 4. Model selection, training & prediction

```
python model_benchmark/final_model_selection/scripts/run_final_selection.py   # nested CV: K + classifier selection
python model_benchmark/final_model_freeze/scripts/train_final_model.py        # freeze XGB (K=580) on all 411 pairs
python 03_model_training/predict_all_frozen.py                                # score the prediction space
```

### 5. Evaluation & wet-lab candidates

```
python model_benchmark/scripts/paired_statistics.py   # DeLong / paired bootstrap / BH-FDR
python 04_model_evaluation/run_shap_attribution.py    # exact TreeSHAP attribution (reactions + subsystems)
python 04_model_evaluation/train_ecfp4or_xgb.py       # fingerprint baseline
python 05_wetlab_selection/litcheck31.py              # literature audit (flags only)
python 05_wetlab_selection/score_wetlab30.py          # rescore the designed panel
python 05_wetlab_selection/build_v6_design.py         # final panel design
```

## Key methods & parameters

| Stage            | Method                                                        | Key parameters                                                                                   |
| ---------------- | ------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| Combination rule | R4 conservative averaging: mean if a·b > 0, min if a·b ≤ 0    | Selected from R1–R4 by downstream nested-CV ROC-AUC (highest under all four classifiers)         |
| Activity mapping | Sigmoid + linear rescale; GPR AND = min, OR = max             | k = 1, θ = 0; [x_min, x_max] = [0.5, 1.0]; uncovered genes default to activity 1.0               |
| Flux simulation  | pFBA reference + directional bounds + linear L1-MOMA          | Reference growth 0.9824 h⁻¹; slack 1e-6; MIN_ACTIVITY=0.5, ACTIVITY_THRESHOLD=0.8, WT_FLUX_THRESHOLD=0.01, SLACK_FACTOR=0.5 |
| Features         | Non-additive flux na_r = ΔAB − ΔA − ΔB (2,583 reactions)      | Zero-variance + frequency filter (≥10%, \|x\| > 1e-6) + row-wise L1 + ANOVA F ranking → Top-K=580 |
| Classification   | LR / RF / XGB / SVM, nested cross-validation                  | Outer 5-fold × 5 repetitions (25 folds), inner 5-fold; frozen XGB max_depth=6, n_estimators=300, seed 42 |
| Statistics       | DeLong test; paired bootstrap; Benjamini–Hochberg FDR         | Bootstrap N = 2,000, seed 42; conclusions drawn on adjusted q values                             |
| Interpretability | Exact TreeSHAP + iJO1366 subsystem aggregation                | 580 reactions; top reactions PPK2, EX_g3pg_e, GRXR                                               |
| Fingerprint base | ECFP4 (1024-bit, Morgan r=2) bitwise OR + XGBoost             | 4:1 stratified split, seed 60 (328 train / 83 test)                                              |
| Selection        | Literature audit (flag only) + availability + mechanism cover | Adjuvant at 1/4 × its own MIC; readout = fold reduction of the partner drug's MIC                |

## Score sign convention

**In this project's data, `score < 0` means SYNERGY and `score > 0` means ANTAGONISM.**

Verified against the source paper's own `Interacion sign` column (Brochado et al., _Nature_ 2018, supplementary; n = 381):

| Interacion score | Interacion sign | count |
| ---------------- | --------------- | ----- |
| < 0              | Synergy         | 161   |
| > 0              | Antagonism      | 220   |

A sanity check: `Trimethoprim + Sulfamonomethoxine = −0.500` and is labelled Synergy — the classic folate double-block, as expected.

Consequently:

| Quantity                       | Meaning                                     |
| ------------------------------ | ------------------------------------------- |
| label = 1 in metadata*.csv     | synergy (label = 0 = antagonism)            |
| model score (predict_proba)    | **P(synergy)**                              |
| Ranking candidates             | sort by **descending** model score          |

## Data sources

* **iJO1366**: genome-scale metabolic model of _E. coli_ K-12 MG1655 (Orth et al., 2011; BiGG Models, King et al., 2016). 1,367 genes, 2,583 reactions, 1,805 metabolites, 39 subsystems.
* **Gene fitness**: Nichols et al., _Cell_ 2011, _Phenotypic Landscape of a Bacterial Cell_ (Keio single-gene deletion collection, Baba et al., 2006): growth fitness across 324 treatment conditions. Only single-drug antibiotic/small-molecule conditions were retained (intermediate dose for multi-dose drugs), giving **106 profiles**. ECK (EcoCyc) identifiers were mapped to BiGG b-numbers (3,979 → 3,798 genes); 1,248 of the 1,367 GEM genes are constrained, the remaining 119 keep default activity 1.0.
* **Training labels** (`metadata_merged.csv`, 411 pairs × 51 drugs): the _E. coli_ BW25113 double-drug combination screen of Brochado et al., _Nature_ 2018 (4×4 dose matrices, Bliss independence scoring). 168 synergistic (label = 1), 243 antagonistic (label = 0). Labels are experimental (not model output), verified against the raw interaction scores, and deduplicated by canonical drug-pair keys.

## Notes

* All code uses relative paths (`../data/`, `../models/`); place the data in the corresponding directories first.
* Linear L1-MOMA is an LP, solved by GLPK. Single-drug flux distributions are solved once and cached for reuse by all combinations involving that drug.
* `run_moma_loop.ps1` is a Windows PowerShell script; use an equivalent shell loop on Linux.
* Model scores rank candidates; they are not calibrated probabilities. Selection is by top-K; a low score is not evidence against a pair.
* The literature audit flags candidates (previously tested pairs, strain/species, reported interaction); it does not auto-delete.
* The wet-lab panel contains 30 designed combinations plus one known synergistic positive control (polymyxin B + rifampicin); the control is counted separately from the 30.

## License

MIT License — see the LICENSE file.
