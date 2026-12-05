# Model card: 30-day readmission risk (XGBoost)

Format adapted from Mitchell et al., 2019, "Model Cards for Model Reporting". All figures are from
`docs/results/metrics.json`, `shift.json`, `challenger.json` and `experiment.json` (seed 0).

## Model details

* **Type:** gradient-boosted trees (XGBoost, `hist`, early stopping on a held-out 15% of training
  patients). Hyperparameters come from a 50-trial Optuna search on that validation split (depth 7,
  learning rate 0.037, subsample 0.60, column sample 0.48, gamma 3.76; full set in `src/readmit/config.py`).
  The model was selected over L2 logistic regression and an MLP by AUROC on the calibration split; both
  baselines were tuned on the same validation split (logistic `C` = 1.0, MLP (128, 64) with `alpha` = 0.1).
  On test, XGBoost leads the tuned logistic regression by +0.011 AUROC (paired CI +0.006 to +0.017).
* **Inputs:** 257 features covering encounter utilisation, medications, demographics, admission and discharge
  categories, diagnosis groups, ICD-9 chapters and comorbidity flags, and patient-history features built only
  from the patient's earlier encounters.
* **Output:** probability of readmission within 30 days of discharge. The raw output is the recommended score
  (see "Calibration" below); Venn-Abers-calibrated output is also produced.
* **Version:** 0.2.0 (v0.1.0 had no history or comorbidity features and hand-set hyperparameters).
  Author: Reagan Kesseku. Licence: MIT.

## Intended use

* **Primary use:** a portfolio demonstration of how a readmission model should be evaluated: ranking
  discharged inpatients with diabetes for a **low-cost, low-harm** follow-up (a phone call or an early clinic visit).
* **Out of scope:** any real clinical decision; denying or rationing care; use outside adult inpatients
  with diabetes; use at any hospital without local validation.

## Training data

UCI Diabetes 130-US Hospitals 1999–2008 (Strack et al., 2014), CC BY 4.0. After removing death and hospice
discharges: 99,340 encounters from 69,987 patients. Split by patient into train 59,521 (of which 9,079 are held
out for early stopping and tuning), calibration 19,875 and test 19,944 encounters.

**History features and the time proxy.** The public data has no dates, so `encounter_id` order is used as the
time order within each patient. Each history feature aggregates only encounters of the same patient with a
smaller id, and a unit test checks that changing later encounters never changes earlier features. In deployment
these features must be computed from the patient's actual EHR history as of the discharge.

## Metrics (test split, 95% patient-clustered bootstrap CIs)

| Metric | Value |
|---|---|
| AUROC | 0.688 (0.675–0.702); v0.1.0 0.681, paired Δ +0.008 (+0.003 to +0.014) |
| AUPRC (prevalence 0.111) | 0.242 |
| Brier score | 0.0926 |
| ECE, raw / Venn-Abers | 0.0044 / 0.0089 |
| Calibration slope / intercept, raw | 1.04 / 0.04 |
| At threshold 0.15 (Venn-Abers): flag rate, TPR, PPV | 22.9%, 45.6%, 22.1% |
| Net benefit at 0.15 vs. flag everyone | 0.0190 (0.0148–0.0233) vs. −0.046 |

Of the v0.2.0 improvement, history features account for nearly all the test gain (+0.008). Comorbidity coding and
tuning improved validation and calibration AUROC slightly but not test AUROC.

## Use as a follow-up program

Per 1,000 test discharges, calling the top 20% by score (cutoff fixed on the calibration split) makes 201 calls
and reaches 46.3 readmissions (41.8%, CI 39.1–44.4%), 4.3 calls per readmission reached against 9.0 for
untargeted calls. An adapted LACE index reaches an AUROC of 0.575 (0.562–0.588) on the same patients. Under
published transitional-care assumptions (contact $201, relative risk 0.82, readmission $15,200) the top 20%
program saves an expected $86,200 per 1,000 discharges. Calling everyone above the 7.3% break-even risk saves
$120,500, $18,800 (CI $15,300–$22,900) more than calling everyone. These dollar figures are only as good as the
assumptions. See the README for sources and the sensitivity analysis.

## Calibration

The raw model is well calibrated. Post-hoc recalibration on the calibration split, which has a slightly higher
readmission rate (11.7% vs. 11.1% in test), did not improve ECE (paired Δ −0.0045, CI −0.0052 to +0.0016).
A deployment should monitor calibration-in-the-large locally and recalibrate only when drift is detected.
In deployment-style holdouts (`readmit shift`) the model under-predicted held-out emergency admissions by 22%
(O/E 1.22) and referral admissions by 19%. An intercept-only update fitted on 1,000 local encounters removed most
of the drift (calibration-in-the-large +0.23 → +0.01 and +0.20 → +0.03), and 250 encounters were too few.

## Subgroup performance

At threshold 0.15: TPR is 0.49 for women vs. 0.41 for men, and 0.52 for patients under 50 vs. 0.44–0.45 for older
bands. Patients with race recorded as *unknown* (n = 459) or *Other* (n = 355) are flagged rarely (6.5%, 11.5%)
and have TPR 0.10 and 0.31, with wide CIs. Asian patients (n = 138) are too few to estimate. These gaps must be
reviewed before any use, for example with group-specific thresholds or by examining why these records carry
fewer risk signals.

## Ethical considerations

* **Proxy variables:** `payer_code` ranks fifth by mean |SHAP|. It can encode socioeconomic status. It is kept
  here so that its influence is visible; a deployment should test whether removing it changes the subgroup gaps.
* **Label bias:** the label records readmission to the same health system only. Patients readmitted elsewhere
  appear as negatives, and this may differ systematically by group. The same limitation applies to the history features.
* **Feedback loops:** if flagged patients receive interventions, future labels and history features will be affected.

## Caveats

One dataset from data now 15+ years old. There is no true temporal or external validation: the later-encounter
and leave-one-group-out holdouts (AUROC 0.651–0.693) are proxies, because the data has no dates or hospital
identifiers.
Encounters are clustered within patients; the CIs account for this.
