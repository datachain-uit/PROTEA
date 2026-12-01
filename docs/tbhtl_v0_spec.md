# TB-HTL v0 specification

*English translation of the specification `docs/tbhtl_v0_spec.md` (original in Vietnamese), frozen on 23/10/2026 before
any code was written and before the first K2 run, amended on 24/10/2026 and with a presentation note of 25/10/2026.
Content, values and dates are unchanged; dates are written day/month/year. The paper calls the model TB-HTL; the pre-registration files call it TB-HTL v0.
File and folder names follow the PROTEA layout (see `docs/original_names.md`); commit hashes refer to the original
project repository.*

Following the supervisor review of 22/10/2026, item 6.3 and Appendix B1. Scope: **scenario K2 only**, target IBM (A),
sources Job Change (B) and HR 14,999 (C) run separately, schema levels L0, L1, L1_noAge and, from the amendment of
24/10, L1_core, L2 (`prereg/k2_concepts.json`, `prereg/prereg_k2.yaml`), k in {10, 20, 50, 100}, R = 30 splits, M = 5
draws within each split. C3 (random dropout of the private branch during pre-training) is left for after the mid-term review.

## Model

For employee *i* of the target domain:

    logit p_i = b + s(z_i) + z_i * w_s + x_i * w_p

| Symbol | Meaning |
|---|---|
| z_i | concepts shared with the source at the schema level considered, C1 alignment |
| s(z_i) | logit of the source model: LR (C = 1) trained on the whole source domain with C1-aligned z; fixed, used as an offset |
| x_i | features **only the target has** at the schema level considered: the IBM columns of that level minus the columns already used for the shared concepts; numeric z-score, categorical one-hot, fitted on the k samples |
| w_s | correction coefficients of the shared branch, penalty 1/2*lambda_s*||w_s||^2 (large lambda_s -> keep the source model as it is) |
| w_p | coefficients of the private branch, penalty 1/2*lambda_p*||w_p||^2, **lambda_p = 1 fixed** (equal to the penalty of LR C = 1 in Gate 0) |
| b | intercept, not penalised |

Objective: sum of the log-loss over the k samples + the two penalty terms; optimised with L-BFGS-B (reference code in
Appendix B1 of the review).

## Components, ablations and mechanism hypotheses

| Component | v0 implementation | Ablation | Hypothesis (tested) |
|---|---|---|---|
| **C1** alignment | Rank normalisation (QuantileTransformer -> normal) of the shared concepts, fitted separately on the training part of each domain, without labels (as in Gate 0; assumption N9: the target organisation has complete records but few labels) | **-C1**: use the source scale (z-score fitted on the source) | H-C1: zero-shot and TB-HTL at k <= 20 drop when C1 is removed |
| **C2** two branches | Shared branch = offset s(z) + correction w_s; private branch = x with its own penalty lambda_p | **-C2**: drop the private branch (x has 0 columns). At L0, x has 0 columns anyway, so -C2 equals the full version | H-C2: the benefit of C2 (full - (-C2)) increases from L0 -> L1 -> L2 |
| **C4** transfer strength by k | lambda_s chosen by stratified cross-validation on the k samples themselves, number of folds = min(3, n_positive, n_negative), grid fixed in advance {0.1; 1; 10; 100; 10^4}, criterion **mean log-loss on the validation folds; on a tie take the largest lambda** (trust the source when the data cannot tell); n_fold < 2 -> lambda_s = 1. *(Version frozen on 23/10: criterion PR-AUC, tie -> smallest lambda; changed per V1 of the review of 24/10, see the last section)* | **-C4**: lambda_s = lambda_p = 1 fixed on [z, target-specific columns] (TBHTL_mC4). *Not the same as ANCHOR_LR*: in K2, ANCHOR_LR corrects on [z, all target columns of the level] (presentation corrected on 25/10, V9 of the review of 25/10) | H-C4: the chosen lambda_s decreases as k increases; TB-HTL causes no negative transfer beyond 0.01 PR-AUC at k = 100 |
| Control | s(z) from a source model trained on **shuffled source labels** (seed 0), everything else unchanged | - | The benefit disappears -> the benefit comes from source knowledge, not only from regularisation |

## Difference from the existing baselines

| Gate 0 baseline | Form | Difference from TB-HTL v0 |
|---|---|---|
| ANCHOR_LR | offset s(z) + [z, x]*delta, one lambda = 1 for every coefficient | TB-HTL separates the two penalties and **chooses lambda_s by k** (C4); it corrects on the private columns instead of all target columns. ANCHOR_LR is a **separate baseline**, not the -C4 ablation (V9 of the review of 25/10; at B-L0, k = 10: PR-AUC 0.220 against 0.215) |
| STK_LR | LR on [all features x, s(z)] - the coefficient of s is learned freely | TB-HTL fixes the coefficient of s to 1 (offset) and anchors the correction at 0 |
| DAUME_LR | augmentation with shared/private features, trained jointly on source and target data | TB-HTL does not retrain on source data at the target step; it only uses s(z) and chooses the anchoring strength by k |
| RANKAVG-RF | rank average of the target-only RF score and the zero-shot score, w chosen by cross-validation | TB-HTL is a single linear model; RANKAVG-RF mixes scores after prediction |

## Evaluation (per the K2 pre-registration)

- Compared with: the strongest target-only baseline at the same schema level (6 baselines + LightGBM, AdaBoost), the
  target-only baseline preselected by cross-validation (M1), the 8 transfer baselines, the ablations and the control.
- Main metric PR-AUC; secondary AUC-ROC, Brier, ECE, F1 and G-Mean (threshold at the positive rate of the k samples).
  Paired differences by split (after averaging the M = 5 draws), 95% CI with the Nadeau-Bengio correction, Holm within
  each comparison family, MDE.
- GO criterion (amendment 24/10, V2): delta >= 0.02 and Holm-adjusted p < 0.05, Holm family = all transfer methods x k <= 50
  of one (source, level), plus the condition of no negative transfer beyond 0.01 at k = 100. RQ6 compares TB-HTL v0 with
  the best transfer baseline in the useful region; tie rates and the distribution of lambda_s by k are reported.
- Known risk (review of 22/10): at L1, target-only Random Forest is stronger than LR at small k, so the linear TB-HTL v0
  may not beat the strongest target-only baseline. This is a valid result and must be reported.

## No changes after seeing the results

Any change (lambda grid, lambda selection criterion, encoding, non-linear private branch, ...) is called v0.1 onwards and recorded
in the deviation list with its reason and commit.

*Frozen on: 23/10/2026 * commit: `79a0a4cdb24e8178a5e63dc3c6b013791ed0fab2`*


## Amendment of 24/10/2026 (supervisor review of 24/10/2026, V1; deviation list entry 10)

| Item | Version frozen on 23/10 | After the amendment | Reason |
|---|---|---|---|
| lambda_s selection criterion | mean PR-AUC on the validation folds | mean log-loss on the validation folds | At k = 10 (2 positives, 2 folds) the fold PR-AUC takes only a few values: ties in 68-78% of draws (Table A4b, review of 24/10); log-loss almost never ties |
| On a tie | smallest lambda (0.1 - weakest anchoring) | largest lambda (strongest anchoring - trust the source) | The old rule was systematically biased against transfer at small k and confounded H-C4 |
| Recorded | - | number of tied lambda values (`n_ties`) for each selection | Report the tie rate by k |

By the convention in the previous section, changing the lambda selection criterion is a change of specification. The change
was decided by the supervisor (decision 1, review of 24/10) from diagnostics that used only the labels of the k training
samples, not the K2 test labels. However, the K2 results under the version frozen on 23/10 had been seen by the team
before the review was received (deviation list entry 9), so the report presents both runs. The method name in the code
stays `TBHTL`; the results of the run under the version frozen on 23/10 are in `results/k2_first_run`, those after the
amendment in `results/k2`.


**Presentation note (25/10, V9 of the review of 25/10):** at L0, the test TB-HTL - (-C2) is reported as "not applicable"
(delta = 0 by design); this test **stays in the registered Holm family** so that testing is not loosened after seeing the
results. This corrects the presentation, not the design (deviation list entry 16).
