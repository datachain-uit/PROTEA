# PROTEA

Code, pre-registration files, split files and aggregated results for the paper
"A Pre-Specified Evaluation Protocol for Cross-Domain Transfer in Employee Attrition Prediction with Limited Labels".

## Overview

PROTEA (PRe-specified prOtocol for Transfer Evaluation in Attrition prediction) evaluates transfer from heterogeneous
public HR sources against strong target-only baselines with at most 50 target labels. It combines shared splits and
nested label budgets, strong reference baselines (the strongest target-only baseline and PRESEL), paired comparisons
with the Nadeau-Bengio corrected t statistic and Holm adjustment, GO/PIVOT rules fixed in advance (Gate 0, K2), and
controls with a deviation list.

The four domains are A = IBM, B = Job Change, C = HR 14,999 and D = Babushkin (exploratory). Gate 0 evaluates the pairs
A-B, A-C (main) and A-D (exploratory) with all target features; K2 evaluates target IBM with sources Job Change and
HR 14,999 at feature-poor schema levels (L0, L1, L1_noAge, L1_core, L2).

## Repository structure

```
src/        experiment code (data loading, splits, C1 alignment, methods, statistics, GO/PIVOT rules)
prereg/     pre-registration files (English translations), K2 concept lists and the K2 split file
results/    aggregated results and run configurations (per-row predictions are not included)
tests/      tests on synthetic data
docs/       deviation list, TB-HTL v0 specification, map of original names, source pages of the datasets
```

| Module | Purpose |
|---|---|
| `src/hr_data.py`, `src/pairs.py` | loading and de-duplication of the four datasets; shared concepts of each pair |
| `src/splits_gate0.py`, `src/splits_k2.py` | R = 30 stratified 80/20 splits with nested label budgets k (K2: M = 5 draws per split) |
| `src/zero_shot_pair.py`, `src/zero_shot_ab.py`, `src/zero_shot_summary.py` | zero-label experiment (RQ1): in-domain versus cross-domain, encodings std and C1 |
| `src/gate0_ab.py`, `src/gate0_pair.py` | Gate 0 runs: target-only baselines, transfer methods, shuffled-source controls |
| `src/gate0_decision.py` | Gate 0 GO/PIVOT rule, learning-curve table, same-family and control comparisons |
| `src/gate0_supplement.py` | LightGBM, AdaBoost, small-k XGBoost and PRESEL on the Gate 0 splits; Brier, ECE, F1, G-Mean; floor check |
| `src/gate0_tie_neutral.py`, `src/gate0_mde.py`, `src/gate0_score_correlation.py`, `src/gate0_vs_presel.py`, `src/learning_curves.py` | Gate 0 sensitivity and descriptive analyses |
| `src/k2_concepts.py`, `src/k2_run.py`, `src/k2_coral.py`, `src/k2_eval.py` | K2 concept lists, runs (including TB-HTL v0 and PRESEL), CORAL at L0, analysis and GO/PIVOT rule |
| `src/k2_floor_check.py`, `src/k2_coral_covariance.py`, `src/k2_presel_holm_k50.py`, `src/k2_registered_rule.py` | K2 checks and descriptive analyses |
| `src/tradaboost.py`, `src/tradaboost_run.py`, `src/tradaboost_eval.py` | TrAdaBoost baseline and its separate comparison family |
| `src/c1_sensitivity.py`, `src/c1_sensitivity_eval.py` | sensitivity of zero-shot to the C1 alignment (C1 versus C1_MID) |
| `src/data_summary.py` | per-domain overview and direction of each shared concept |
| `src/env_info.py` | records the environment, the Git state and line-ending-independent hashes |

The method names in the code and in the result files are: target-only `LR`, `RF`, `XGB`, `XGB_SMALLK`, `CAT`
(CatBoost), `STACK`, `LightGBM`, `AdaBoost`, `TabPFN` (TabPFN v2), `PRESEL`; transfer `ZS` (zero-shot), `STK_LR`,
`STK_XGB`, `OFF_XGB`, `DAUME_LR`, `RANKAVG`, `ANCHOR_LR`, `RANKAVG_RF`, `CORAL`, `TRADA`; the two-branch heterogeneous
transfer learning model `TBHTL` (TB-HTL in the paper, TB-HTL v0 in the pre-registration files) with ablations
`TBHTL_mC1`, `TBHTL_mC2`, `TBHTL_mC4`; the suffix `_SHUF` marks the shuffled-label controls.
The strongest target-only baseline is the best of LR, RF, XGB, CAT, STACK and TabPFN by mean test PR-AUC at each k; in K2
the pre-registered set also contains XGB_SMALLK, LightGBM and AdaBoost, none of which was the best in any cell
(`results/k2/k2_learning_curve.csv`).

## Installation

Python 3.13 with the versions pinned in `requirements.txt`, the environment of the independent re-run. The configuration
files of the K2, Gate 0, C1 sensitivity and TrAdaBoost runs do not record library versions; those of the Gate 0 supplement
record Python 3.12.10 on Windows (`results/gate0_supplement/config_*.json`). The C1 sensitivity, TrAdaBoost and Gate 0
supplement runs used Python 3.12.10 with older library versions (deviation list, entry 27). The independent re-run with the
pinned versions reproduced the C1 results value by value, the TrAdaBoost results with the same conclusions, and the
pipeline check of the Gate 0 supplement (target B, 42 values) within 1e-16 (entries 27, 38, 42, 43).

```bash
pip install -r requirements.txt
python -m pytest -q tests        # tests on synthetic data, no dataset needed
```

TabPFN v2 was run separately on a GPU (Google Colab, T4) with `tabpfn==2.1.3`: open a Colab notebook with a GPU
runtime, clone this repository, install `requirements.txt` and `tabpfn==2.1.3`, upload the dataset files to `data/`, and
run the commands below with `--only TabPFN --device cuda`. The result files are written next to the CPU results and
combined by the analysis scripts.

## Data

The four datasets are public and are **not redistributed** here. Download them, place them in `data/` under the file
names below and check them with `sha256sum data/*.csv` (on macOS: `shasum -a 256 data/*.csv`). De-duplication is done
by [`src/hr_data.py`](src/hr_data.py) (A, B) and [`src/pairs.py`](src/pairs.py) (C, D) before any split. The source pages of
A, B, C and D, printed on the day they were checked, are in [`docs/sources/`](docs/sources/) (two PDFs per source page: the file
page and the license and provenance section; for HR 14,999 also the two pages of the giripujar version). The PDFs in docs/sources/ are printouts of third-party web pages, kept to
document provenance; they are not covered by the MIT License of this repository.

| | IBM (A) | Job Change (B) | HR 14,999 (C) | Babushkin (D) |
|---|---|---|---|---|
| Source page | kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset | kaggle.com/datasets/arashnic/hr-analytics-job-change-of-data-scientists | kaggle.com/datasets/liujiaqi/hr-comma-sepcsv | kaggle.com/datasets/davinwijaya/employee-turnover |
| Version checked | Version 1 | Version 1 | Version 1 | Version 1 |
| File used | `WA_Fn-UseC_-HR-Employee-Attrition.csv` | `aug_train.csv` (`aug_test.csv` is not used) | `HR_comma_sep.csv` | `turnover.csv` |
| SHA-256 of the file used | `a5c31e38bd7fafc9bc333884eb181b06b41b8e5e488e8f7ccb27199fb3be7659` | `8b78da3482032500df40d5359c36ba4a59e28ccd6fc272b050dcf6dee37f114c` | `2510e274a90547f34c7b0db5a4ab70282c2710eb54252f14921bf980b81a928c` | `5098600655806f73c151b30432cf6697437928a30283e88c5c0a1cffeac65ceb` |
| Rows before -> after de-duplication | 1,470 -> 1,470 | 19,158 -> 19,084 | 14,999 -> 11,991 | 1,129 -> 953 (13 exact duplicates and 163 repeated records of the same person removed) |
| License as stated by the source | "Database: Open Database, Contents: Database Contents" | CC0: Public Domain | CC0: Public Domain | CC BY-NC-SA 4.0 |
| Provenance as stated by the source | no source given | JanataHack HR Analytics (Analytics Vidhya); Collection Methodology: "Changing data to imbalanced by augmentation" | Sources and Collection Methodology left empty | blog of E. Babushkin (edwvb.blogspot.com/2017/10/employee-turnover-how-to-predict-individual-risks-of-quitting.html) |

Notes on each dataset (source pages viewed on 1 December 2026):

- **IBM (A).** The file used is byte-identical to Version 1 of the source page. IBM is a fictional dataset.
- **Job Change (B).** The file used is byte-identical to Version 1 of the source page. The publisher states that the
  data were changed to imbalanced classes by augmentation, and the label is an intention to change jobs.
- **HR 14,999 (C).** The file used is byte-identical to `HR_comma_sep.csv` of the source page above, downloaded again on
  1 December 2026. The browser history and the file dates on the computer where the file was first downloaded show that
  it was downloaded from that page. The publisher gives no source for the data. The same data are also published as
  kaggle.com/datasets/giripujar/hr-analytics (Version 1, `HR_comma_sep.csv`, SHA-256
  `75c3fa1a5a31d0d13ec70365cd5e1bf2ac6e5fcb4493a7f8a59ddc91d84200e9`, license stated as CC0: Public Domain): the two files
  contain the same 14,999 rows in the same order with identical cell values and differ only in the name of the ninth
  column (`sales` in the file used, `Department` in the giripujar version) and in the line break after the last row
  (present only in the giripujar version; both files use CRLF line endings). Applying the de-duplication of this
  repository to either file gives 11,991 rows with a positive rate of 16.60%. The comparison is in
  [`results/data_summary/hr14999_vs_giripujar.json`](results/data_summary/hr14999_vs_giripujar.json) (script
  [`src/compare_hr14999.py`](src/compare_hr14999.py)). HR 14,999 is a simulated dataset.
- **Babushkin (D).** The URL from which the file was first downloaded was not recorded; the file used is byte-identical
  to Version 1 of the source page above. The label is censored, so pair A-D is exploratory only. Every
  file derived from D in this repository (for example the split indices in [`results/gate0/AD/splits_D_R30.json`](results/gate0/AD/splits_D_R30.json) and the
  per-split results of target D) is subject to CC BY-NC-SA 4.0 and may be used for non-commercial purposes only.

## Pre-registration and deviations

`prereg/` holds English translations of the pre-registration files; the header of each file gives the date of the
original (dates in those files are written day/month/year). TB-HTL is called TB-HTL v0 in these files and in `docs/tbhtl_v0_spec.md`.

| File | Covers |
|---|---|
| `prereg/prereg_k2.yaml` | K2 (feature-poor target), with the amendment made before the main run |
| `prereg/k2_concepts.json` | concept lists of the K2 schema levels |
| `prereg/splits_A_R30_M5.json` | K2 split file (30 splits x 5 draws of the k samples) |
| `docs/tbhtl_v0_spec.md` | TB-HTL v0 specification |
| `prereg/prereg_c1_sensitivity.yaml` | sensitivity of zero-shot to C1 |
| `prereg/prereg_tradaboost.yaml` | TrAdaBoost comparison family |
| `prereg/prereg_gate0_supplement.yaml` | Gate 0 supplement |

The Gate 0 rule (delta >= 0.02 and a corrected 95% CI excluding 0 at some k <= 50, against the strongest target-only
baseline) was fixed before the first Gate 0 run. `docs/deviation_list.md` is the English translation of the deviation
list, which records every change of plan, every exploratory run and every correction in the order they happened.
`docs/original_names.md` maps the original (Vietnamese) file, folder and column names used in the deviation list and in
the run configurations to the names used here.

## Running the main experiments

Run every command from the repository root. Results are written under `results/`; the analysis scripts only read
result files and need no data.

```bash
# Zero-label experiment (RQ1)
python src/zero_shot_ab.py --ibm data/WA_Fn-UseC_-HR-Employee-Attrition.csv --jc data/aug_train.csv --out results/zero_shot_AB
python src/zero_shot_pair.py --pair AC --data A=data/WA_Fn-UseC_-HR-Employee-Attrition.csv C=data/HR_comma_sep.csv
python src/zero_shot_summary.py --pair AC "results/zero_shot_AC/results_zero_shot_AC_*.csv" --out results/zero_shot_AC/zero_shot

# Gate 0 (pairs A-B, A-C; A-D exploratory), then the GO/PIVOT decision
python src/gate0_ab.py --ibm data/WA_Fn-UseC_-HR-Employee-Attrition.csv --jc data/aug_train.csv
python src/gate0_pair.py --pair AC --data A=data/WA_Fn-UseC_-HR-Employee-Attrition.csv C=data/HR_comma_sep.csv
python src/gate0_pair.py --pair AD --data A=data/WA_Fn-UseC_-HR-Employee-Attrition.csv D=data/turnover.csv
python src/gate0_decision.py results/gate0/AB
python src/gate0_decision.py results/gate0/AC AC
python src/gate0_supplement.py new --target A --data A=data/WA_Fn-UseC_-HR-Employee-Attrition.csv   # likewise B, C, D

# K2 (target IBM, sources Job Change and HR 14,999), CORAL at L0, then the analysis
python src/k2_run.py --data A=data/WA_Fn-UseC_-HR-Employee-Attrition.csv B=data/aug_train.csv C=data/HR_comma_sep.csv
python src/k2_coral.py --data A=data/WA_Fn-UseC_-HR-Employee-Attrition.csv B=data/aug_train.csv C=data/HR_comma_sep.csv
python src/k2_eval.py results/k2

# TrAdaBoost
python src/tradaboost_run.py --setting g0 --pair AB --data A=data/WA_Fn-UseC_-HR-Employee-Attrition.csv B=data/aug_train.csv
python src/tradaboost_run.py --setting k2l0 --data A=data/WA_Fn-UseC_-HR-Employee-Attrition.csv B=data/aug_train.csv C=data/HR_comma_sep.csv
python src/tradaboost_eval.py

# C1 sensitivity analysis
python src/c1_sensitivity.py --pair AB --data A=data/WA_Fn-UseC_-HR-Employee-Attrition.csv B=data/aug_train.csv
python src/c1_sensitivity.py --pair AC --data A=data/WA_Fn-UseC_-HR-Employee-Attrition.csv C=data/HR_comma_sep.csv
python src/c1_sensitivity_eval.py
```

The pre-registered runs refuse to start with real labels while tracked files have uncommitted changes, and the runs of
the later pre-registrations also refuse while the pre-registration has no `frozen_commit`; `--check`, `--check-zs` and
`--shuffle-target` (floor checks with shuffled target labels) can always be run.

Result files and the parts of the paper they support:

| Paper | Result files |
|---|---|
| Table 2, Sect. 4.1: rows after de-duplication, positive rate, shared features at levels L0 and L1, univariate AUC of each concept | `results/data_summary/domain_overview.csv`, `results/data_summary/concept_direction.csv` (`src/data_summary.py`); `prereg/k2_concepts.json` (L0 and L1 concept lists) |
| Sect. 4.2: model parameters | `results/gate0/*/config_*.json`, `results/k2/config_*.json`; `src/gate0_pair.py` (`CFG`), `prereg/prereg_k2.yaml` |
| Sect. 3: split files and nested k samples | `results/gate0/*/splits_*_R30.json`, `prereg/splits_A_R30_M5.json` |
| Sect. 3: shuffled-source controls (`_SHUF`) and shuffled-target floor checks | `results/gate0/*/gate0_shuffled_source_control.csv`; `results/k2/k2_floor_check.csv`; `results/gate0_supplement/results_floor_check_BA.csv`; `results/k2_coral`, `results/tradaboost`, `results/c1_sensitivity` (`*_shuffled_target*`) |
| Fig. 2, Sect. 5.1: delta, CI, Holm p and decision of the 16 Gate 0 and K2 settings | `results/gate0/{AB,AC,AD}/gate0_tests.csv`, `results/gate0/{AB,AC,AD}/gate0_conclusion.txt`; `results/k2/k2_tests.csv`, `results/k2/k2_conclusion.csv` |
| Sect. 5.1: MDE and score correlation by split | `results/gate0_summary/gate0_mde.csv`, `results/gate0_summary/gate0_mde_table.csv`, `results/gate0_summary/gate0_score_correlation.csv`; column `MDE80` of `results/k2/k2_tests.csv` |
| Sect. 5.1: comparison with PRESEL (Gate 0: 144 tests; K2: 276 tests at k <= 50) and the neutral tie rule | `results/gate0_supplement/gate0_presel_tests.csv`, `results/gate0_supplement/gate0_presel_summary.csv`; family "Report: transfer - preselected target-only" of `results/k2/k2_tests.csv` (registered Holm family) and `results/k2/k2_presel_holm_k50.csv` (Holm over k <= 50, a change made after the results, deviation list entries 49 and 51); neutral tie rule (on a tie, the w closest to 0.5): `results/gate0_tie_neutral/`, `results/k2/k2_ties.csv` |
| Sect. 3, Sect. 5.1: K2 under the GO rule as first registered (first run and main run) | `results/k2/k2_registered_rule.csv`, `results/k2/k2_registered_rule_summary.csv`; `results/k2_first_run/` |
| Sect. 5.2: zero-label ratios | column `ratio_above_chance` of `results/zero_shot_{AB,AC,AD}/zero_shot_tests.csv` |
| Fig. 3, Sect. 5.3: Gate 0 learning curves up to k = 500 and test positive rates | `results/gate0_summary/learning_curves.csv`, `results/gate0_summary/learning_curves_positive_rate.csv`; `results/gate0/*/gate0_learning_curve_table.csv` |
| Sect. 5.4: RQ4 (12 tests) and RQ5 (TB-HTL against the best transfer method) | `results/k2/k2_h5.csv`; families "RQ6: TB-HTL - best transfer" and "RQ6: ablation TB-HTL" of `results/k2/k2_tests.csv` (RQ5 in the paper) |
| Sect. 5.5: TrAdaBoost (18 tests) | `results/tradaboost/tradaboost_tests.csv` |
| Sect. 5.6: C1 versus C1_MID; CORAL at L0; PRESEL in 12 cases | `results/c1_sensitivity/c1_main_tests.csv`, `results/c1_sensitivity/c1_secondary_tests.csv` (Gate 0 rows; for the K2-L0 rows see deviation entry 56); `results/k2_coral/coral_covariance_split_summary.csv`, `results/k2_coral/concept_variance.csv`; `results/gate0_supplement/` |
| Sect. 3: independent re-run on a second machine | `docs/deviation_list.md`, entries 22, 26, 27, 38, 42, 43 |
| Sect. 6: PR-AUC of the strongest baseline with 10 labels and the gain from 10 more labels | `results/gate0/*/gate0_learning_curve_table.csv`, `results/gate0_summary/learning_curves.csv` |
| Sect. 6: post hoc A-C mapping without tenure (chosen after seeing the univariate directions) | `results/gate0_AC_without_tenure/gate0_tests.csv`, `results/gate0_AC_without_tenure/gate0_learning_curve_table.csv` (with tenure: `results/gate0/AC/gate0_tests.csv`); deviation list, entries 1 and 58 |

`results/k2_first_run/` holds the K2 run made under the rule as first registered; its aggregated files were produced by
the version of `src/k2_eval.py` in force at that time, and `src/k2_registered_rule.py` applies that rule to both runs.
The configuration files record the original runs; their hashes refer to the original files (see `docs/original_names.md`).

## License

The code and the result files generated by this project are released under the MIT License (see LICENSE). The four
public datasets are not covered by this license and remain under the terms of their original sources (see Data). Files
derived from a dataset, such as split indices, are also subject to that dataset's terms. The PDFs in docs/sources/ are
printouts of third-party web pages, kept to document provenance; they are not covered by the MIT License of this repository.

## Contact

Thu Nguyen, thunta@uit.edu.vn
