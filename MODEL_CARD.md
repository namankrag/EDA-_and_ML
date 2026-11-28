# Model Card — Loan Approval Prediction (Wave A1 re-run)

## Provenance — single clean run

- **Run date:** 2026-11-27
- **Produced by:** one clean top-to-bottom execution of `project.ipynb`
  (`jupyter nbconvert --execute --inplace`), and independently reproduced
  byte-identically by `python train.py` (same `metrics.json`, same
  `loan_model.joblib` SHA-256).
- **Data:** `loan_approval_data.csv` — 1,000 rows, 950 labelled
  (298 Approved / 652 Rejected, 31.4% approved); 50 rows dropped for a missing target.
  - Data SHA-256: `7045ee59aa3866972e639f3aa04a885286d82da1102f519037d3e4db57b7ec99`
- **Model file:** `loan_model.joblib`
  - SHA-256: `ef665004760f80b5827fea38b752a987e499e0a5b2c8a11b975c26f4325be30d`
  - Size: 157 KiB (160,813 bytes); object: scikit-learn `Pipeline` (steps `prep` → `model`),
    reloaded and re-scored in the notebook after dumping.
  - **SHA-verified, not signed.** `joblib.load` is pickle deserialization:
    `app.py` verifies the SHA-256 recorded in `metrics.json` *before* loading,
    so the check is a pre-load integrity check, **not** a cryptographic
    signature. A substituted artifact whose hash also matches the hash in
    `metrics.json` would still load — the hash only proves the file is
    unchanged relative to what `metrics.json` records, not that it came from
    this repo's own `train.py` run. Mitigation: pin the SHA in `metrics.json`,
    validate the loaded object after load (scikit-learn `Pipeline`,
    `predict_proba`, expected features), and only ever run artifacts produced
    by this repo's own `train.py` run. Loading is **not** claimed to be
    "safe" — it is SHA-verified, not signed.
  - **Accepted residual (B3, Round 2, 2026-11-27).** Everything checkable
    without a signing key is now checked: SHA-256 before load, Pipeline /
    `predict_proba` / expected-features / final-estimator-class
    (`GradientBoostingClassifier`) validation after load, and a
    scikit-learn version-drift warning against the training version
    recorded in `metrics.json` (1.8.0). What remains open is a targeted
    substitution: anyone able to replace both `loan_model.joblib` *and*
    the hash in `metrics.json` can ship a different model that passes
    every check above. Closing that gap needs a cryptographic signature —
    the artifact signed at train time with a private key and verified
    against a published public key — and no such key or signature exists
    for this repo, so none is invented here. Until one is set up, the
    control is procedural, not cryptographic: only load artifacts
    produced by this repo's own `train.py` run, in the pinned
    environment, and re-verify the SHA after any transfer.
- **Random state:** 42 everywhere (split, CV, stochastic models, bootstrap, permutation).
- **Split:** 80/20 stratified, train n=760 (approval 31.3%), test n=190 (approval 31.6%).

## Environment (recorded in the notebook and `metrics.json`)

Python 3.12.3 (note: Python 3.11.9 was requested but is not installed in this
VM — no 3.11 interpreter was available, so 3.12.3 was used and is recorded here;
re-running under 3.11 may give trivially different results), NumPy 2.2.6,
pandas 2.3.3, matplotlib 3.10.7, seaborn 0.13.2, scikit-learn 1.8.0,
SciPy 1.16.3, joblib 1.5.2.

## Selected model

- **Model:** Gradient Boosting, **selected on cross-validation only**
  (highest tuned `best_score_`), never on the test set.
- **Tuned CV F1:** 0.9515 (5-fold stratified CV on the training set only)
- **Full `best_params_`:** `learning_rate=0.03, max_depth=2, n_estimators=200, subsample=1.0`
- **Preprocessing:** median imputation + `StandardScaler` (numeric),
  most-frequent imputation + `OneHotEncoder(drop="if_binary")` (categorical),
  all inside the pipeline (split before preprocessing, so leak-free).
- **Feature engineering:** NOT kept. Paired per-fold F1 differences (FE − no-FE)
  were LR +0.0080 ± 0.0336, RF +0.0044 ± 0.0314, GB +0.0002 ± 0.0063, and
  tuned GB with FE scored CV F1 0.9393 vs 0.9515 without FE.

## Headline test metrics — single evaluation of the chosen model (test n=190)

Threshold 0.5, chosen on out-of-fold training predictions by the explicit rule
"minimise 5·FP + 1·FN" (illustrative 5:1 cost; no real bank costs exist).
Probabilities are **uncalibrated** Gradient Boosting scores.

| Metric | Value | 95% CI |
|---|---|---|
| Accuracy | 0.9632 | bootstrap [0.937, 0.989]; Wilson [0.926, 0.982] |
| Precision (Approved) | 0.9077 | bootstrap [0.833, 0.971]; Wilson [0.813, 0.957] |
| Recall (Approved) | 0.9833 | bootstrap [0.945, 1.000]; Wilson [0.911, 0.997] |
| F1 (Approved) | 0.9440 | bootstrap [0.900, 0.982] |
| ROC-AUC | 0.9873 | bootstrap [0.974, 0.997] |
| Average precision (PR-AUC) | 0.9701 | bootstrap [0.939, 0.993] |

**Confusion matrix (test, t=0.5): TN 124 / FP 6 / FN 1 / TP 59.**
Check: precision = 59/65 = 0.9077, recall = 59/60 = 0.9833,
F1 = 0.9440, accuracy = 183/190 = 0.9632 — all derived from these counts.

Both classes (test): Rejected P 0.99 / R 0.95 / F1 0.97 (support 130);
Approved P 0.91 / R 0.98 / F1 0.94 (support 60).

## Cross-validation (training set only, mean ± std, F1)

Gradient Boosting 0.9325 ± 0.0201, Random Forest 0.9022 ± 0.0290,
Decision Tree 0.8880 ± 0.0358, SVM (rbf) 0.8322 ± 0.0448,
Logistic Regression 0.7622 ± 0.0452, Naive Bayes 0.7492 ± 0.0360,
KNN 0.6941 ± 0.0641, Dummy (most_frequent) 0.0000 ± 0.0000 (accuracy 0.6868 ± 0.0032).
All seven baseline models plus Dummy were also test-evaluated at 0.5 — see
`metrics.json` (`baseline_test_at_0.5`, `tuned_test_at_0.5`).

Tuned CV F1 (`best_score_`, full `best_params_` in `metrics.json`):
DT 0.9313, RF 0.9108, GB 0.9515, LR 0.7632, KNN 0.7308, SVM 0.8392, NB 0.7492.

## Key drivers

Correlations with the target (final labelled frame, n=950):
Credit_Score **+0.490**, DTI_Ratio **−0.472** (next strongest |r| ≈ 0.13).
Gini importance shares: DTI_Ratio 52.07%, Credit_Score 37.64%,
Applicant_Income 7.54%, Loan_Amount 2.56%, rest ≤ 0.06% each.
Permutation importance on test (F1 drop): Credit_Score 0.384, DTI_Ratio 0.323,
Applicant_Income 0.086, Loan_Amount 0.053, all other raw features ≈ 0.
650 / 0.40 rectangle: 325 rows inside, 83.1% approved inside vs 4.5% outside;
90.6% of all approvals are inside — concentrated, not deterministic.

## Limitations — read before using

- **Synthetic / demo data.** Near-zero skew, zero IQR outliers in every column,
  exactly 50 missing values in every column, and a near-deterministic
  Credit/DTI rule. Scores measure replication of past approval decisions in
  this file, not default risk (no repayment/default column exists). Do not
  claim NPA reduction or production underwriting performance.
- **Small test set** (n=190, 60 positives) — see the wide CIs above.
- **`DTI_Ratio` is undefined** in the data/repo (no formula, numerator,
  denominator or timing). Leakage through DTI cannot be ruled out.
- **No fairness check exists.** Gender, Marital_Status and Property_Area are
  model inputs; no disparate-impact analysis was run and **no fair-lending
  compliance is claimed**. Excluding protected attributes is a pending decision.
- Probabilities uncalibrated; threshold rule uses an illustrative 5:1 cost.
- `best_score_` is mildly optimistic (best of many grid points on the same
  CV splits); no nested CV was run. EDA used all 950 labelled rows, including
  test rows (descriptive only; the modelling pipeline is leak-free).
- Missingness: 649/1,000 rows have ≥1 missing value; complete-case GB CV F1
  was 0.9637 ± 0.0210 on 306 complete training rows vs 0.9325 ± 0.0201 imputed —
  a different (smaller, possibly easier) subset, so this is a sensitivity flag,
  not a like-for-like comparison.

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt  # see note on Python 3.12.3 above
.venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace project.ipynb
# or: .venv/bin/python train.py
```

The notebook regenerates `assets/*.png`, `loan_model.joblib` and `metrics.json`.
`train.py` writes `loan_model.joblib` and `metrics.json` only — it produces no PNG assets.
`metrics.json` is the single source of truth for README / app numbers.
