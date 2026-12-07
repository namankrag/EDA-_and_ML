# Model Card — Loan Approval Prediction

## Provenance — single clean run

- **Run date:** 2026-12-07
- **Produced by:** one clean top-to-bottom execution of `project.ipynb`
  (`jupyter nbconvert --execute --inplace`), and reproduced independently by
  `python train.py`. Both give the same `metrics.json` and the same
  `loan_model.joblib` SHA-256.
- **Data:** `loan_approval_data.csv`. It has 5,000 rows, of which 4,417 are labelled
  (1,357 Approved / 3,060 Rejected, 30.7% approved). 583 rows were dropped because the target is missing.
  - Data SHA-256: `60d87e0a8566c6cabc93a35e36648dbafb824607cc2fed41bf25a6795e58e45a`
- **Model file:** `loan_model.joblib`
  - SHA-256: `3eaf0455a14cf1cf6b99a2419f81ad58943bb93f31af78d0cff83ac66cab7b6f`
  - Size: 43 MiB (45,140,267 bytes). The 600 unpruned trees account for the size.
    The object is a scikit-learn `Pipeline` (steps `prep` → `model`); the notebook
    reloads it and re-scores it after dumping.
  - **Integrity is checked by SHA-256; the file is not signed.** `joblib.load` deserializes a pickle.
    `app.py` checks the file against the SHA-256 recorded in `metrics.json`
    *before* loading it. After loading, it checks that the object is a `Pipeline`, that it
    has `predict_proba`, that it expects the right input features, and that the final estimator
    is the class for `selected_model` (`ExtraTreesClassifier`). It also warns if the
    scikit-learn version differs from the training version (1.8.0).
  - **Accepted residual risk (B3).** Anyone who can replace both `loan_model.joblib`
    *and* the hash in `metrics.json` can ship a different model that passes every
    check. Closing that gap needs a cryptographic signature, and none exists for
    this repo. Until one does, the control is a procedure: only load artifacts
    produced by this repo's own notebook or `train.py` run.
- **Random state:** 42 everywhere (split, CV, stochastic models, bootstrap, permutation).
- **Split:** 80/20 stratified. Train n=3,533 (30.7% approved); test n=884 (30.8% approved).

## Environment (recorded in the notebook and `metrics.json`)

Python 3.11.9, NumPy 2.4.3, pandas 3.0.2, matplotlib 3.10.9, seaborn 0.13.2,
scikit-learn 1.8.0, SciPy 1.17.1, joblib 1.5.3.

## Selected model

- **Model:** Extra Trees, **selected on cross-validation only** (the highest tuned
  `best_score_`); the test set played no part in the choice.
- **Tuned CV F1:** 0.9744 (5-fold stratified CV on the training set only).
  Random Forest is next at 0.9690.
- **Full `best_params_`:** `n_estimators=600, max_features=0.3, min_samples_leaf=1, class_weight=None`
- **Preprocessing** (all inside the pipeline, fitted after the split, so it is leak-free):
  - Numeric columns: median imputation + `StandardScaler`.
  - Categorical columns: most-frequent imputation + `OneHotEncoder(drop="if_binary")`.
  - **`MissingIndicator` flags for `Credit_Score` and `DTI_Ratio`.**
- **Why the missing flags:** without them, a missing credit score is imputed to the median
  (≈676), close to the 650 approval boundary, so "unknown" looks "borderline".
  Before the flags, the out-of-fold error rate on those rows was 7.9%, against 1.6%
  elsewhere.
- **Feature engineering:** not kept.
  - Paired per-fold F1 differences (FE − no-FE): LR +0.0189 ± 0.0104, RF −0.0101 ± 0.0071, GB +0.0071 ± 0.0075.
  - Tuned GB scored CV F1 0.9297 with FE and 0.9381 without.

## Headline test metrics — single evaluation of the chosen model (test n=884)

The threshold is 0.55. It was chosen on out-of-fold training predictions by the explicit rule
"minimise 5·FP + 1·FN", an illustrative 5:1 cost (no real bank costs exist).
The probabilities are **uncalibrated** Extra Trees scores.

| Metric | Value | 95% CI |
|---|---|---|
| Accuracy | 0.9864 | bootstrap [0.979, 0.993]; Wilson [0.976, 0.992] |
| Precision (Approved) | 1.0000 | bootstrap [1.000, 1.000]; Wilson [0.985, 1.000] |
| Recall (Approved) | 0.9559 | bootstrap [0.930, 0.978]; Wilson [0.924, 0.975] |
| F1 (Approved) | 0.9774 | bootstrap [0.964, 0.989] |
| ROC-AUC | 0.9998 | bootstrap [0.999, 1.000] |
| Average precision (PR-AUC) | 0.9995 | bootstrap [0.999, 1.000] |

**Confusion matrix (test, t=0.55): TN 612 / FP 0 / FN 12 / TP 260.**
All four metrics follow from these counts:

- Precision = 260/260 = 1.000
- Recall = 260/272 = 0.9559
- F1 = 520/532 = 0.9774
- Accuracy = 872/884 = 0.9864

Per class (test):

- Rejected: P 0.98 / R 1.00 / F1 0.99 (support 612)
- Approved: P 1.00 / R 0.96 / F1 0.98 (support 272)

At t=0.50 the same model scores test F1 0.9870 (FP 1, FN 6). That cutoff was **not**
adopted: switching to it after seeing the test result would be choosing on test.

**Overfitting check.** The CV F1 is 0.974 and the test F1 is 0.977, a gap inside the CI.
The test set was used once, after selection. Fully grown trees fit the training rows
perfectly by construction, so training-set accuracy is not meaningful here; CV and test are.

## Cross-validation (training set only, mean ± std, F1)

Baseline (default settings):

| Model | CV F1 |
|---|---|
| Extra Trees | 0.9732 ± 0.0096 |
| Random Forest | 0.9681 ± 0.0059 |
| SVM (rbf) | 0.9261 ± 0.0072 |
| KNN | 0.9084 ± 0.0154 |
| Gradient Boosting | 0.9077 ± 0.0081 |
| Decision Tree | 0.8982 ± 0.0062 |
| Naive Bayes | 0.7472 ± 0.0243 |
| Logistic Regression | 0.7443 ± 0.0124 |
| Dummy (most_frequent) | 0.0000 ± 0.0000 (accuracy 0.6929) |

All eight baseline models and the Dummy were also scored on test at 0.5; see
`metrics.json` (`baseline_test_at_0.5`, `tuned_test_at_0.5`).

Tuned CV F1 (`best_score_`; full `best_params_` are in `metrics.json`):

| Model | Tuned CV F1 |
|---|---|
| Extra Trees | 0.9744 |
| Random Forest | 0.9690 |
| KNN | 0.9652 |
| SVM | 0.9634 |
| Gradient Boosting | 0.9381 |
| Decision Tree | 0.8985 |
| Logistic Regression | 0.7572 |
| Naive Bayes | 0.7472 |

## Key drivers

- **Correlations with the target** (labelled frame, n=4,417): Credit_Score **+0.494**,
  DTI_Ratio **−0.468**. The next strongest is Applicant_Income at +0.143.
- **Gini importance shares:**
  - Credit_Score 22.5%
  - DTI_Ratio 20.1%
  - Applicant_Income 4.8%
  - Loan_Amount 3.9%
  - The two missing flags 1.5% and 1.4%
  - The rest is spread thinly. Extra Trees splits at random, so its Gini shares are flatter than boosting's.
- **Permutation importance on test** (F1 drop):
  - Credit_Score 0.332
  - DTI_Ratio 0.299
  - Applicant_Income 0.026
  - Employment_Status 0.022
  - Loan_Amount 0.017
  - Everything else below 0.01
- **The 650 / 0.40 rectangle** (Credit_Score ≥ 650, DTI_Ratio ≤ 0.40):
  - 1,251 rows fall inside it.
  - 83.5% of those are approved, against 9.9% outside.
  - 76.9% of all approvals are inside.
  - So approvals are concentrated in the rectangle, but it does not decide them.

## Fairness check (test set, t=0.55)

Descriptive only; nothing was selected on it. Rows with the attribute missing are
left out. TPR = share of genuine approvals the model approves; FPR = share of
genuine rejections it approves. Selection-rate ratio = lowest / highest predicted
approval rate within the attribute.

| Attribute | Group | n | Actual approval | Predicted approval | TPR | FPR |
|---|---|---|---|---|---|---|
| Gender | Female | 297 | 33.7% | 32.3% | 0.960 | 0.000 |
| Gender | Male | 468 | 27.6% | 26.9% | 0.977 | 0.000 |
| Marital_Status | Married | 499 | 28.7% | 27.3% | 0.951 | 0.000 |
| Marital_Status | Single | 292 | 33.9% | 32.5% | 0.960 | 0.000 |
| Property_Area | Rural | 246 | 28.1% | 26.4% | 0.942 | 0.000 |
| Property_Area | Semiurban | 161 | 34.8% | 34.2% | 0.982 | 0.000 |
| Property_Area | Urban | 382 | 30.4% | 28.8% | 0.948 | 0.000 |

Selection-rate ratios:

- Gender 0.83
- Marital_Status 0.84
- Property_Area 0.77

**Equal opportunity.** TPR varies by at most 4.0 points between groups, and no group
gets a false approval.

**Demographic parity.** Property_Area is under the common 0.8 rule of thumb. The
gap is already in the labels: the actual approval rates are 28.1% Rural and 34.8%
Semiurban. A model trained to copy past decisions copies their gaps too, so this
check describes the model; it does not certify it.

## Limitations — read before using

- **Synthetic / demo data.**
  - Evidence: near-zero skew, zero IQR outliers in every column, 11–12% missing in
    every column, small continuous noise on count columns, and a near-deterministic
    Credit/DTI rule.
  - What the scores mean: how well the model replicates the approval decisions in this
    file. They do not measure default risk; no repayment/default column exists.
  - Do not claim NPA reduction or production underwriting performance.
- **Near-perfect scores reflect the data, not real-world skill.** The label is close to a
  rule on two features, so ranking models above about 0.97 F1 is mostly noise.
- **`DTI_Ratio` is undefined** in the data and the repo (no formula, numerator,
  denominator or timing). Leakage through DTI cannot be ruled out.
- **Fairness is checked, not certified.** Gender, Marital_Status and Property_Area
  are still model inputs, and the model reproduces the group gaps already in the
  past decisions (see "Fairness check" above). **No fair-lending compliance is
  claimed.** Whether to exclude protected attributes is a pending decision.
- **Probabilities are uncalibrated**, and the threshold rule uses an illustrative 5:1 cost.
- **`best_score_` is mildly optimistic:** it is the best of many grid points on the same
  CV splits, and no nested CV was run.
- **EDA used all 4,417 labelled rows**, including the test rows. It is descriptive only;
  the modelling pipeline is leak-free.
- **Missingness:**
  - 4,620 of 5,000 rows have at least one missing value.
  - On the 348 complete training rows, GB CV F1 was 0.933 ± 0.018, against 0.908 ± 0.008 with imputation.
  - The complete rows are a different, smaller subset, so treat this as a sensitivity flag, not a like-for-like comparison.

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace project.ipynb
# or: .venv/bin/python train.py
```

The notebook regenerates `assets/*.png`, `loan_model.joblib` and `metrics.json`.
`train.py` writes `loan_model.joblib` and `metrics.json` only; it produces no PNG assets.
`metrics.json` is the single source of truth for the README and app numbers.
