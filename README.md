# readmission-risk-audit

[![CI](https://github.com/rkesseku/readmission-risk-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/rkesseku/readmission-risk-audit/actions/workflows/ci.yml)

**Who should get the follow-up call after discharge?** A 30-day readmission costs a US hospital about
$15,200 on average (Weiss & Jiang, 2021, HCUP Statistical Brief #278), and follow-up programs that prevent
some of them cannot reach every patient. This repo turns a readmission risk model into a priced follow-up
program and checks whether it still works in settings it was not trained on.

> **Headline.** Calling the riskiest 20% of discharges reaches **42% of 30-day readmissions** (95% CI 39–44%)
> at **4.3 calls per readmission reached**, against 9.0 for untargeted calls. Under published
> transitional-care assumptions that program saves an expected **$86,200 per 1,000 discharges**
> (CI $76,100–$96,100).

**Against a known bar.** The model's test AUROC is 0.688 (0.675–0.702). An adapted LACE index
(van Walraven et al., 2010, the standard bedside readmission score, published C statistic 0.684) reaches
0.575 (0.562–0.588) on the same test patients. The HOSPITAL score (Donzé et al., 2013, C statistic 0.71) needs
discharge hemoglobin and sodium, which this data does not record.

Data: 99,340 encounters from the public [UCI Diabetes 130-US Hospitals](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)
data. Every number below comes from a run of the code (`docs/results/*.json`). Every interval is a bootstrap
that resamples patients, not encounters. Two-page summary: [`docs/brief/brief.pdf`](docs/brief/brief.pdf).
Full write-up: [`docs/brief/technical_report.pdf`](docs/brief/technical_report.pdf).

## The follow-up program

Per 1,000 test discharges (19,944 discharges, 11.1% readmitted). Score cutoffs for each program size are
fixed on the calibration split, as a deployed program would fix them. "Prevented" and "net saving" use the
assumptions in the next table.

| Program | Calls | Readmissions reached | Calls per readmission reached | Prevented | Net saving (95% CI) |
|---|---|---|---|---|---|
| Model, top 10% | 100 | 28.2 (25.5% of all) | 3.5 | 5.1 | $57,200 |
| **Model, top 20%** | 201 | **46.3 (41.8%)** | **4.3** | 8.3 | **$86,200 ($76,100–$96,100)** |
| Model, top 30% | 302 | 60.4 (54.6%) | 5.0 | 10.9 | $104,400 |
| Model, risk ≥ 7.3% (break-even) | 743 | 98.6 (89.2%) | 7.5 | 17.8 | $120,500 ($108,200–$134,100) |
| Adapted LACE ≥ 10 | 137 | 22.2 (20.1%) | 6.1 | 4.0 | $33,300 |
| Adapted LACE ≥ 8 | 401 | 54.7 (49.4%) | 7.3 | 9.8 | $68,900 |
| Rule: inpatient stay in the prior year | 336 | 55.6 (50.2%) | 6.0 | 10.0 | $84,500 |
| Untargeted 20% | 200 | 22.1 (20.0%) | 9.0 | 4.0 | $20,300 |
| Call everyone | 1,000 | 110.6 (100%) | 9.0 | 19.9 | $101,600 ($87,800–$115,500) |
| Call nobody | 0 | 0 | – | 0 | $0 |

| Assumption | Base | Range tested | Source |
|---|---|---|---|
| Cost of a 30-day readmission | $15,200 | $10,900–$16,400 (by payer) | Weiss & Jiang (2021), HCUP SB #278 |
| Cost of a transitional-care contact | $201 | $100–$402 (half to double, my choice) | CMS Physician Fee Schedule 2025, CPT 99495, national non-facility rate |
| Effect of transitional care (relative risk) | 0.82 | 0.73–0.91 (its 95% CI) | Leppin et al. (2014), *JAMA Intern Med*, 42 randomized trials |
| Cost of a nurse phone call | $4.69 | – | Liu et al. (2020), *J Healthc Manag* |
| Effect of a phone call (relative risk) | 0.974 | – | Yiadom et al. (2020), *Med Care*, FUTR-30 trial: 14.9% vs 15.3% |

What the numbers say:

* **With limited capacity, the model doubles the yield of every call** (4.3 vs 9.0 calls per readmission
  reached) and beats the obvious rule. The rule reaches fewer readmissions (55.6) with more calls (336) than
  the model's top 30% (60.4 with 302).
* **Calling everyone would also pay under these assumptions**, because the break-even risk
  $201 / (0.18 × $15,200) = 7.3% is below the 11.1% base rate. A top 20% program saves $15,400 less than calling
  everyone (CI $6,800–$24,700 less) while spending a fifth as much. The model's best use without a capacity limit
  is the break-even policy, which skips the lowest-risk 26% of patients and saves $18,800 (CI $15,300–$22,900) more than
  calling everyone. On the decision curve this is net benefit 0.048 (0.043–0.053) vs 0.040 (0.035–0.046) for
  treating everyone at threshold 0.073. Expected net saving is exactly (saving per reached readmission − cost per
  call) × net benefit at the break-even threshold, so the program view and the decision curve are one analysis.
* **The intervention matters more than the model.** A $4.69 phone call with almost no measured effect makes
  calling everyone best, and the model adds nothing beyond saving calls. Across every tested range, the top 20%
  program stays cost-saving, from $22,900 per 1,000 discharges (RR 0.91) to $149,500 (RR 0.73).
  The model beats the better default strategy by the most, up to $115,500 (at relative risk 0.70 and $500 per contact) per 1,000 discharges, when a contact
  costs about what an average patient's expected saving is worth ([value surface](docs/brief/figures/value_surface.png),
  [tornado](docs/brief/figures/tornado.png)).

![Follow-up program by size](docs/brief/figures/program_capacity.png)

The bootstrap intervals hold the assumptions fixed and describe sampling uncertainty only. The assumptions are
the bigger uncertainty, which is why the sensitivity analysis is part of the result. The $201 fee for one
transitional-care visit probably understates the cost of the multi-component programs behind the pooled 0.82
effect, and the relative risk is applied equally to every contacted patient.

## Does it hold up in a new setting?

The data has no hospital identifiers or dates, so nine holdouts stand in for deployment elsewhere: the latest
20% of encounters by encounter id, and leave-one-group-out by admission source (emergency, referral, transfer) and by
the five largest specialties. For group holdouts the model is developed only on patients who never appear in the
held-out group (`readmit shift`, [`docs/results/shift.json`](docs/results/shift.json)).

| Held-out setting | n | AUROC (95% CI) | Random-split model, same group | Calibration slope | O/E | Sensitivity at 0.15 |
|---|---|---|---|---|---|---|
| Later 20% of encounters | 19,868 | 0.690 (0.677–0.702) | 0.723 | 1.11 | 0.93 | 0.43 |
| Admitted via emergency | 55,848 | 0.672 (0.664–0.680) | 0.681 | 0.86 | 1.22 | 0.34 |
| Admitted on referral | 30,433 | 0.682 (0.671–0.693) | 0.692 | 1.08 | 1.19 | 0.29 |
| Transferred in | 6,185 | 0.678 (0.652–0.706) | 0.676 | 1.11 | 1.00 | 0.34 |
| Internal medicine | 14,237 | 0.669 (0.656–0.684) | 0.655 | 0.90 | 1.07 | 0.37 |
| Emergency/trauma specialty | 7,419 | 0.693 (0.666–0.716) | 0.680 | 0.97 | 0.92 | 0.48 |
| Family/general practice | 7,252 | 0.682 (0.666–0.699) | 0.701 | 0.97 | 1.10 | 0.39 |
| Cardiology | 5,278 | 0.651 (0.626–0.675) | 0.627 | 1.03 | 0.90 | 0.25 |
| Surgery (all) | 4,963 | 0.684 (0.657–0.706) | 0.693 | 0.96 | 1.01 | 0.35 |

* **Ranking travels.** AUROC stays between 0.651 and 0.693, close to what the random-split model gets on the
  same groups. The largest gap is the later-encounters holdout (0.690 vs 0.723, unpaired).
* **Calibration does not.** Held-out emergency admissions are under-predicted by 22% (O/E 1.22,
  calibration-in-the-large +0.23, CI +0.20 to +0.26) because the development set had a lower base rate (8.2% vs
  12.0%). Sensitivity at the fixed 0.15 threshold falls to 0.34, against 0.44 for the random-split model's raw output. Referral admissions behave the same way.
* **A small local sample fixes it.** An intercept-only update from 1,000 local encounters (median of 50 random
  draws, scored on the rest) brings calibration-in-the-large from +0.23 to +0.01 for emergency admissions (ECE 0.021
  → 0.011) and from +0.20 to +0.03 for referrals (ECE 0.017 → 0.007). With 250 encounters the update is too noisy
  and made ECE worse where calibration was already fine (later encounters 0.008 → 0.016). Refitting the slope as
  well was never better than the intercept-only update.

![Deployment-style holdouts](docs/brief/figures/shift.png)

## Can a stronger model do better?

Two challengers faced the same rule the original experiment used (beat XGBoost on both the validation and the
calibration split), with paired patient-bootstrap CIs on test (`readmit challenger`,
[`docs/results/challenger.json`](docs/results/challenger.json)).

| Model | Validation | Calibration | Test | Test Δ vs XGBoost (95% CI) | Passes rule |
|---|---|---|---|---|---|
| XGBoost (headline) | 0.690 | 0.686 | 0.688 | – | – |
| XGBoost with 15 previous-encounter features | 0.693 | 0.688 | 0.691 | +0.003 (−0.001 to +0.006) | yes |
| LightGBM, native categoricals incl. raw ICD-9 codes | 0.690 | 0.679 | 0.682 | −0.006 (−0.011 to −0.0005) | no |

The sequence features passed the rule but their test gain is indistinguishable from zero. LightGBM was worse.
CatBoost was the intended native-categorical model, but it could not be installed in the build environment.
The sequence features are not folded into the headline model, so every other number here comes from one
model. Once patient history is in, this data supports an AUROC of about 0.69 and little more.

## Technical details

### Data

[UCI *Diabetes 130-US Hospitals for years 1999–2008*](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)
(101,766 inpatient encounters for patients with diabetes at 130 US hospitals, from Strack et al., 2014,
*BioMed Research International*, "Impact of HbA1c measurement on hospital readmission rates").
Licence: CC BY 4.0. The data is **not** included in this repo.

```bash
mkdir -p data/raw && cd data/raw
curl -L -o diabetes130.zip "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"
unzip diabetes130.zip   # gives diabetic_data.csv and IDS_mapping.csv
```

Cleaning follows Strack et al. Encounters ending in death or hospice are removed, since those patients
cannot be readmitted. The three diagnosis codes are mapped from ICD-9 to nine disease groups, and the
target is `readmitted == "<30"`. After cleaning, 99,340 encounters from 69,987 patients remain, 11.3% of them positive.

### Method

| Step | What is done |
|---|---|
| Split | 60 / 20 / 20 train / calibration / test **by patient** (no patient in two splits). 15% of training patients held out for early stopping and tuning |
| Features | 8 utilisation counts, 23 diabetes-medication flags, ordinal age, one-hot categoricals (levels with < 20 training rows pooled as `Rare`), plus the blocks kept by the experiment below: 257 features |
| History | built from each patient's **earlier** encounters only: number of earlier encounters, earlier <30-day and any-time readmissions, earlier inpatient days, maximum earlier inpatient and emergency counts, a first-encounter flag. `encounter_id` order is the time proxy because the public data has no dates |
| Diagnoses | nine Strack groups, plus ICD-9 chapters for each of the three codes, 13 comorbidity flags (for example heart failure, chronic kidney disease, COPD, diabetic complications) and a distinct-chapter count |
| Models | L2 logistic regression, XGBoost (early-stopped, hyperparameters from a 50-trial Optuna search on the validation split), an MLP (scikit-learn). The two baselines are tuned on the **same validation split**: logistic `C` over a log grid 1e-4 to 1e2 (7 values), MLP width {(32), (64, 32), (128, 64)} × L2 `alpha` {1e-4, 1e-3, 1e-2, 1e-1}. Calibration and test data are not used for tuning |
| Selection | best AUROC on the **calibration** split. The test split is touched only for the final report |
| Calibration | Platt scaling, isotonic regression, and inductive Venn-Abers (Vovk & Petej, 2014), all fitted on the calibration split. Venn-Abers was pre-specified as the headline calibrator |
| Metrics | AUROC, AUPRC, Brier, ECE (10 equal-mass bins), calibration slope and intercept. 95% CIs from a 500-draw bootstrap that resamples **patients**, not encounters |
| Utility | decision curve: net benefit vs. "flag everyone" / "flag no one" for thresholds 0.05–0.40 (Vickers & Elkin, 2006) |
| Fairness | by age band, sex and race: O/E ratio, ECE, TPR and FPR at a 0.15 threshold, each with a clustered-bootstrap CI. Groups under 200 test encounters are reported as insufficient |
| Explanation | exact TreeSHAP from XGBoost's `pred_contribs`, one-hot levels summed back to the source variable |
| Follow-up program | programs calling the top 5–50% of discharges (score cutoffs fixed on the calibration split), the break-even policy, a prior-inpatient rule, an adapted LACE index, call everyone, call nobody. Calls, readmissions reached, prevented, cost and net saving per 1,000 discharges with patient-bootstrap CIs. One-way sensitivity and a cost × effect surface (`readmit.program`) |
| Known bar | adapted LACE index (van Walraven et al., 2010) on the same test patients, with a paired AUROC CI (`readmit.lace`) |
| New settings | later 20% of encounters, leave-one-group-out by admission source and specialty, local intercept or logistic recalibration on 250 or 1,000 encounters, 50 draws each (`readmit shift`) |
| Challengers | previous-encounter features and LightGBM with native categoricals, same selection rule, paired CIs (`readmit challenger`) |

The 0.15 threshold is illustrative. It corresponds to judging that a post-discharge intervention is worthwhile
if catching one patient who will be readmitted justifies flagging about 5.7 patients needlessly (odds
0.15/0.85). A real
deployment would set it with the clinical team.

### Model results

The numbers in this section come from `readmit experiment` (seed 0, 50 Optuna trials) followed by `readmit run-all`
(seed 0, 500 bootstrap draws), recorded in [`docs/results/experiment.json`](docs/results/experiment.json)
and [`docs/results/metrics.json`](docs/results/metrics.json). The test split has 19,944 encounters from
13,998 patients, with a prevalence of 11.1%.

**Model-improvement experiment (XGBoost).** Each step builds on the previous one and is kept only if
AUROC rises on *both* the validation and the calibration split. The test split was never used for selection.
Test deltas are measured against the original model, with paired, patient-clustered bootstrap 95% CIs.

| Step | Validation AUROC | Calibration AUROC | Test AUROC | Test Δ vs. original (95% CI) | Kept |
|---|---|---|---|---|---|
| 0. Original (v0.1.0, 180 features) | 0.677 | 0.673 | 0.6805 | – | – |
| 1. + patient-history features | 0.689 | 0.684 | 0.6883 | +0.0079 (+0.0041 to +0.0119) | yes |
| 2. + ICD-9 chapters and comorbidity flags | 0.690 | 0.685 | 0.6885 | +0.0081 (+0.0030 to +0.0135) | yes |
| 3. + Optuna tuning (50 trials) | 0.693 | 0.687 | 0.6883 | +0.0078 (+0.0027 to +0.0135) | yes |

Almost all of the gain came from the history features. Richer diagnosis coding and tuning each passed the
selection rule by small margins on validation and calibration (+0.001 and +0.002 to +0.003) but added nothing
measurable on test. Step 3's validation figure is optimistic because Optuna tuned on that split. The final
configuration (all three steps) is stored in [`src/readmit/config.py`](src/readmit/config.py), and `run-all` uses it.
`run-all` now fits XGBoost with 2 threads instead of 4. Histogram sums are then accumulated in a different order,
which moves its test AUROC from the experiment's 0.6883 to 0.6880. The experiment table was not re-run.

**Discrimination and calibration on the test split (final configuration, tuned baselines)**

The validation-split grid search chose logistic `C` = 1.0, with validation AUROC 0.683. The previous fixed
`C` = 0.1 scored 0.683 as well, and every value from 1e-4 to 1e2 lay within 0.0035. For the MLP it chose
hidden layers (128, 64) and `alpha` = 0.1 (validation AUROC 0.671 vs. 0.654 for the previous fixed (64, 32),
`alpha` = 0.01). XGBoost scored 0.690 on the same split. Selection on the calibration split still picks
XGBoost (calibration AUROC 0.686 vs. 0.669 for logistic regression and 0.657 for the MLP).

| Model | AUROC (95% CI) | AUPRC | Brier | ECE uncalibrated | ECE Venn-Abers |
|---|---|---|---|---|---|
| XGBoost (selected) | 0.688 (0.675–0.702) | 0.242 | 0.0926 | 0.0044 | 0.0089 |
| Logistic regression (`C` = 1.0) | 0.677 (0.663–0.692) | 0.226 | 0.0936 | 0.0070 | 0.0078 |
| MLP (128, 64), `alpha` = 0.1 | 0.667 (0.653–0.682) | 0.214 | 0.0949 | 0.0201 | 0.0086 |

* With both baselines tuned on the same validation split as XGBoost, XGBoost still beats logistic regression,
  by **+0.011 AUROC** (paired CI +0.006 to +0.017). Against the untuned `C` = 0.1 baseline the gap was
  +0.012 (+0.006 to +0.017). Tuning barely moved logistic regression (test AUROC 0.676 → 0.677), so the earlier
  comparison was not materially inflated. The gap is real but small. Tuning helped the MLP more
  (0.657 → 0.667), cutting XGBoost's lead over it from +0.031 to **+0.022** (+0.014 to +0.029).
* **Post-hoc calibration did not help the selected model.** Raw XGBoost (trained on log-loss) was already
  well calibrated (ECE 0.0044, slope 1.04). Venn-Abers gave ECE 0.0089. The paired difference is
  −0.0045 (95% CI −0.0052 to +0.0016), so the interval includes zero. The calibration split
  happens to have a slightly higher readmission rate (11.7%) than the test split (11.1%), and the calibrators
  carry that offset into their test predictions. Calibration clearly helped the MLP (ECE 0.0201 → 0.0086, raw slope 0.69).
  The lesson is to recalibrate when there is evidence of miscalibration rather than by reflex.

**Decision curve.** At the 0.15 threshold the selected model (Venn-Abers output) flags 22.9% of
discharges, catches 45.6% of readmissions (TPR) with PPV 22.1%, and has a net benefit of
**0.0190 (95% CI 0.0148–0.0233)** against −0.046 for flagging everyone (the original model scored 0.0155).
Its net benefit is positive and above both default strategies at every threshold from 0.05 to 0.40
([decision curve](docs/results/decision_curve.png)).

**Fairness audit** (selected model, Venn-Abers, threshold 0.15, with the full table in `metrics.json`)

| Group | n | Flag rate | TPR (95% CI) | O/E (95% CI) |
|---|---|---|---|---|
| Female | 10,877 | 23.6% | 0.489 (0.458–0.515) | 0.96 (0.91–1.01) |
| Male | 9,067 | 22.0% | 0.413 (0.370–0.455) | 0.90 (0.85–0.96) |
| Age < 50 | 3,276 | 22.4% | 0.524 (0.453–0.598) | 0.94 (0.85–1.01) |
| Age 50–69 | 7,816 | 20.1% | 0.449 (0.408–0.487) | 0.98 (0.92–1.04) |
| Age 70+ | 8,852 | 25.5% | 0.439 (0.409–0.471) | 0.90 (0.86–0.95) |
| African American | 3,775 | 25.0% | 0.462 (0.406–0.520) | 0.96 (0.87–1.03) |
| Caucasian | 14,802 | 23.1% | 0.464 (0.438–0.492) | 0.93 (0.89–0.97) |
| Race unknown | 459 | 6.5% | 0.095 (0.000–0.181) | 1.11 (0.82–1.45) |

* Sensitivity is lower for men than for women (gap 0.08) and for patients aged 50 and over than for those under 50.
* Patients with race recorded as *unknown* are flagged far less often and have much lower sensitivity, and the
  same holds for those recorded as *Other* (flag rate 11.5%, TPR 0.31). The groups are small, so the CIs are wide, but the direction is a red flag
  that a deployment review would have to investigate.
* O/E below 1 in most groups reflects the calibration-split offset described above (slight over-prediction).
* Asian patients (138 test encounters) are below the 200-encounter minimum and are not estimated.

**What drives predictions.** By mean |SHAP|, the top variables are discharge disposition, inpatient visits
in the prior year, the history feature *maximum earlier inpatient count*, medical specialty and payer code
([figure](docs/results/importance.png)). Payer code is a plausible
socioeconomic proxy (see the [model card](docs/model_card.md)).

Figures: [reliability](docs/results/reliability.png) · [ROC](docs/results/roc.png) ·
[decision curve](docs/results/decision_curve.png) · [subgroup audit](docs/results/subgroup_audit.png) ·
[importance](docs/results/importance.png). A short summary is in [`docs/brief/brief.pdf`](docs/brief/brief.pdf).

## Limitations

* **The economics are a model, not a trial.** One relative risk is applied to every contacted patient, only
  readmission costs are counted, and the $201 contact fee probably understates the cost of the programs behind
  the pooled 0.82 effect. The sensitivity analysis shows how much the answer depends on these choices.
* **The holdouts are proxies.** The public data has no dates or hospital identifiers, so encounter-id order
  stands in for time and admission source or specialty stands in for a new hospital.
* **History features rely on the same proxy.** Because splits are by patient, a patient's earlier encounters
  are always in the same split, so no information crosses splits. At deployment these features must come from
  the patient's real EHR history as of discharge.
* **The LACE comparison uses an adaptation** (Charlson from three ICD-9 codes, emergency visits over a year
  rather than six months), so it is a weaker version of the validated instrument.
* The cohort is patients with diabetes from 1999–2008. Race, sex and payer are as recorded administratively, and the
  label counts only readmissions to the same health system. The fairness audit measures disparities but does
  not establish their cause.

## How to run

```bash
pip install -e ".[dev]"
readmit experiment              # history -> diagnoses -> Optuna; writes docs/results/experiment.json (~35 min CPU)
readmit run-all                 # models, calibration, program, LACE, DCA, audit -> docs/results/metrics.json (~12 min)
readmit shift                   # nine deployment-style holdouts + local recalibration -> shift.json (~20 min)
readmit challenger              # previous-encounter features and LightGBM -> challenger.json (~8 min)
readmit run-all --synthetic --out-dir /tmp/smoke   # schema-identical synthetic data; numbers are meaningless
pytest && ruff check src tests  # tests use small synthetic fixtures only, no downloads
```

`experiment` needs `optuna` (`pip install ".[experiment]"`) and `challenger` needs `lightgbm`
(`pip install ".[challenger]"`). Rebuild the figures with `Rscript docs/brief/make_figures.R`, then render
`quarto render docs/brief/brief.qmd --to typst` and the same for `technical_report.qmd`.

## Layout

```
src/readmit/
  data.py          cleaning, ICD-9 groups/chapters, comorbidities, history features,
                   featuriser, patient split
  models.py        logistic regression, MLP and XGBoost
  calibration.py   Platt, isotonic and Venn-Abers calibrators fitted on the calibration split
  metrics.py       ECE, net benefit, clustered bootstrap
  program.py       follow-up program economics, sensitivity analysis, value surface
  lace.py          adapted LACE index (known bar)
  shift.py         deployment-style holdouts and local recalibration (readmit shift)
  challenger.py    previous-encounter features and LightGBM (readmit challenger)
  fairness.py      subgroup audit
  experiment.py    bounded AUROC experiment (readmit experiment)
  config.py        headline model settings copied from experiment.json
  pipeline.py      split, train, calibrate, evaluate, program, decision curve, audit
  plots.py         quick-look result figures
  cli.py           readmit run-all, experiment, shift and challenger
  synthetic.py     random table with the real schema, for tests and demos
tests/             tests on synthetic data, including no-leakage tests for the history and sequence features
docs/              results/ (metrics, shift, challenger, experiment JSON) · model_card.md ·
                   brief/ (2-page brief, technical report, R figures)
```

## License

MIT © 2026 Reagan Kesseku
