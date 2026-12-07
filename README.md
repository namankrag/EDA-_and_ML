# LoanSense — Loan-Approval Prediction (Demonstration Prototype)

[![Live Demo](https://img.shields.io/badge/Live%20App-loan--approvals.streamlit.app-FF4B4B.svg?logo=streamlit&logoColor=white)](https://loan-approvals.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.11.9-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.8.0-F7931E.svg?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.68.0-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)

[![Test F1](https://img.shields.io/badge/Test%20F1-0.977-brightgreen.svg)](#model-results)
[![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.9998-brightgreen.svg)](#model-results)
[![Accuracy](https://img.shields.io/badge/Accuracy-98.6%25-brightgreen.svg)](#model-results)

<!-- Badges from metrics.json (run 2026-12-07): tuned Extra Trees at cutoff 0.55,
     held-out test n=884. Keep in sync with the tables below. -->

> ⚠️ **Demo data, not validated on real loans.** The dataset's origin is unknown and looks synthetic. The model **replicates past approval decisions**; it does not predict repayment or default, and it is not lending advice.

An end-to-end machine-learning project: exploratory analysis of 5,000 loan applications, a comparison of eight classifiers, and a Streamlit app that scores new applications. The shipped model is a tuned **Extra Trees** classifier. On 884 held-out applications, scored once, it reaches **F1 0.977**, **ROC-AUC 0.9998** and **98.6% accuracy**, with **no false approvals** (12 approvals missed).

---

## The app

`streamlit run app.py` opens two views in one app:

- **Landing page (`/`)** — the project story: a live card scoring three example applicants with the real model, the five-step pipeline, and every figure from the analysis (class balance, missing values, correlations, credit score / DTI distributions, the 650 / 0.40 pattern, approval by band, model comparison, ROC curves, confusion matrix, cutoff trade-off).
- **Working model (`/?view=model`)** — enter an applicant, get an approval probability, a verdict at an adjustable cutoff, what pushed the result and what would change it. Tabs: Predict · Explore the data · How the model performs · About & governance.

Every number the app shows is read from `metrics.json`; nothing is typed in twice.

---

## Key findings

- **Two inputs decide most cases.** Credit Score (r = +0.49) and DTI Ratio (r = −0.47) are the only features that correlate materially with approval. 1,251 applications sit at Credit ≥ 650 and DTI ≤ 0.40; 83.5% of them are approved, against 9.9% outside, and 76.9% of all approvals fall inside.
- **Missing values were the main source of error.** Every column is missing in 555–602 of the 5,000 rows. The pipeline used to fill a missing credit score with the median, which sits next to the 650 boundary, so an unknown score looked borderline: on training data the old model's out-of-fold error rate was **7.9%** where Credit Score or DTI was missing, against **1.6%** elsewhere. Adding a 0/1 "was missing" flag for those two columns, plus an Extra Trees candidate, lifted cross-validated F1 from 0.962 to 0.974.
- **Tree ensembles fit this data best.** Extra Trees, Random Forest and KNN lead; Logistic Regression and Naive Bayes trail far behind (tuned CV F1 0.76 and 0.75), because the approval rule is a sharp, non-linear region rather than a slope.
- **Fairness is checked by group, not certified.** On the test set at cutoff 0.55, each group's predicted approval rate tracks its actual rate across Gender, Marital Status and Property Area; recall differs by at most 4.0 points between groups, and no group gets a false approval. Property Area has the lowest selection-rate ratio, 0.77 (Rural 26.4% vs Semiurban 34.2% predicted), under the common 0.8 rule of thumb. The past decisions show the same gap (28.1% vs 34.8% actual), so the model copies it rather than creating it. No fair-lending compliance is claimed. The full table is in the app's Insights tab and `metrics.json` (`fairness`).

---

## Exploratory data analysis

<p align="center">
  <img src="assets/decision_boundary.png" alt="Credit score vs DTI by outcome" width="820"/>
</p>

<p align="center">
  <img src="assets/target_distribution.png" alt="Target class balance" width="400"/>
  &nbsp;
  <img src="assets/correlation_heatmap.png" alt="Correlation heatmap" width="440"/>
</p>

<p align="center">
  <img src="assets/outcome_distributions.png" alt="Credit score and DTI by outcome" width="420"/>
  &nbsp;
  <img src="assets/approval_by_band.png" alt="Approval rate by band" width="420"/>
</p>

- **Class balance:** 1,357 approved (30.7%) vs 3,060 rejected among 4,417 labelled rows; 583 rows have no outcome and are dropped.
- **Missing values:** 4,620 of 5,000 rows miss at least one value; imputation happens inside the pipeline, after the train/test split.

The model-result charts in `assets/` (ROC, PR, confusion matrix, model comparison, importance, calibration, threshold) are from the previous SVM run; the live app draws current versions from `metrics.json`.

---

## Model results

All numbers from `metrics.json` (run 2026-12-07). Training split 3,533 rows, held-out test 884 rows, stratified 80/20, `random_state=42`.

### Tuned models — selected on cross-validated F1, then each scored once on the test set

| Model | Tuned CV F1 | Test F1 @0.50 | Test ROC-AUC | Test accuracy @0.50 | Best params |
|---|---|---|---|---|---|
| **Extra Trees** (selected) | **0.9744** | 0.9870 | 0.9998 | 0.9921 | `class_weight=None, max_features=0.3, min_samples_leaf=1, n_estimators=600` |
| Random Forest | 0.9690 | 0.9800 | 0.9992 | 0.9876 | `max_depth=None, min_samples_leaf=1, n_estimators=200` |
| KNN | 0.9652 | 0.9780 | 0.9997 | 0.9864 | `n_neighbors=3, weights=distance` |
| SVM (rbf) | 0.9634 | 0.9610 | 0.9983 | 0.9762 | `C=10, gamma=scale` |
| Gradient Boosting | 0.9381 | 0.9551 | 0.9973 | 0.9717 | `learning_rate=0.1, max_depth=4, n_estimators=300, subsample=1.0` |
| Decision Tree | 0.8985 | 0.9274 | 0.9647 | 0.9536 | `ccp_alpha=0, max_depth=10, min_samples_split=2` |
| Logistic Regression | 0.7572 | 0.7794 | 0.9388 | 0.8450 | `C=100, class_weight=balanced` |
| Naive Bayes | 0.7472 | 0.7812 | 0.9360 | 0.8733 | `var_smoothing=1e-09` |

The selection used only the "Tuned CV F1" column. The test columns are reported for comparison; no model, parameter or cutoff was chosen from them.

### Baseline (untuned) 5-fold CV on the training split

| Model | CV F1 (mean ± std) | CV ROC-AUC | CV accuracy |
|---|---|---|---|
| Extra Trees | 0.9732 ± 0.0096 | 0.9993 | 0.9839 |
| Random Forest | 0.9681 ± 0.0059 | 0.9979 | 0.9802 |
| SVM (rbf) | 0.9261 ± 0.0072 | 0.9891 | 0.9544 |
| KNN | 0.9084 ± 0.0154 | 0.9838 | 0.9431 |
| Gradient Boosting | 0.9077 ± 0.0081 | 0.9856 | 0.9408 |
| Decision Tree | 0.8982 ± 0.0062 | 0.9275 | 0.9372 |
| Naive Bayes | 0.7472 ± 0.0243 | 0.9144 | 0.8537 |
| Logistic Regression | 0.7443 ± 0.0124 | 0.9170 | 0.8497 |
| Dummy (most_frequent) | 0.0000 ± 0.0000 | 0.5000 | 0.6929 |

### Selected model on the test set (cutoff 0.55)

| Metric | Value | 95% CI (bootstrap) | 95% CI (Wilson) |
|---|---|---|---|
| Accuracy | 0.9864 | 0.979–0.993 | 0.976–0.992 |
| Precision | 1.0000 | 1.000–1.000 | 0.985–1.000 |
| Recall | 0.9559 | 0.930–0.978 | 0.924–0.975 |
| F1 | 0.9774 | 0.964–0.989 | — |
| ROC-AUC | 0.9998 | 0.999–1.000 | — |
| Average precision | 0.9995 | 0.999–1.000 | — |

Confusion matrix: **612** true rejections, **0** false approvals, **12** missed approvals, **260** true approvals.

**Cutoff.** 0.55 was chosen on out-of-fold predictions on the training split, by minimising 5 × false approvals + 1 × missed approvals (an illustrative 5:1 cost, not a money figure). At 0.50 the test F1 would be 0.987, but choosing the cutoff from test results would leak the test set, so it was not done. Probabilities are not calibrated.

**Overfitting check.** Cross-validated F1 on the training split is 0.974; F1 on the untouched test set is 0.977. A model that memorised its training data would score clearly lower on unseen rows. In the experiments that led to this change, the new setup beat the old one in 14 of 15 repeated-CV folds, so the gain is not one lucky split.

---

## Architecture

```mermaid
flowchart LR
    CSV["loan_approval_data.csv"] --> Split["Stratified 80/20 split"]
    Split --> Pipe["scikit-learn Pipeline"]

    subgraph Prep ["ColumnTransformer"]
        direction TB
        N["Numeric<br/>median imputer + StandardScaler"]
        C["Categorical<br/>mode imputer + OneHotEncoder"]
        M["Missing flags<br/>Credit_Score, DTI_Ratio"]
    end

    Pipe --> Prep
    Prep --> ET["ExtraTreesClassifier<br/>600 trees, max_features=0.3"]
    ET --> Joblib["loan_model.joblib + metrics.json"]
    Joblib --> App["app.py (Streamlit)"]
```

`train.py` is the single training entry point: baseline CV for eight models and a dummy, grid search for each, selection on tuned CV F1, the out-of-fold cutoff rule, one test evaluation, then `loan_model.joblib` and `metrics.json`.

---

## Quick start

Python **3.11.9** (`.python-version`, `runtime.txt`).

```bash
git clone https://github.com/namankrag/EDA-_and_ML.git
cd EDA-_and_ML
python -m venv .venv
# macOS / Linux:  source .venv/bin/activate
# Windows:        .venv\Scripts\Activate.ps1
pip install -r requirements.txt        # app only
pip install -r requirements-dev.txt    # + notebook, matplotlib, seaborn (needed for train.py)
streamlit run app.py                   # http://localhost:8501
```

Retrain with `python train.py` (a few minutes; writes `loan_model.joblib` and `metrics.json`). The app checks the model file against `model_sha256` in `metrics.json` and refuses to load a mismatched model, so always commit the two files together.

`project.ipynb` holds the full analysis notebook (EDA, all 15 chart images in `assets/`, model selection and the write-up). It uses the same pipeline as `train.py` and produces the same `loan_model.joblib` and `metrics.json`; `train.py` is the faster way to retrain without the charts.

---

## Deployment (Streamlit Community Cloud)

Live app: **[loan-approvals.streamlit.app](https://loan-approvals.streamlit.app/)** (not re-verified after this run; Community Cloud apps sleep when idle).

The app needs, next to `app.py`: `loan_model.joblib`, `metrics.json`, `loan_approval_data.csv`, `assets/style.css` and `requirements.txt`. No secrets or environment variables.

1. Push to GitHub.
2. At [share.streamlit.io](https://share.streamlit.io/), create an app from `namankrag/EDA-_and_ML`, your branch, main file `app.py`.
3. Under **Advanced settings**, choose Python 3.11.
4. Deploy, then check that the landing page loads, **Try the model** opens the model view and a prediction can be submitted.

`.gitattributes` keeps `*.csv` byte-identical across platforms. Without it, Git on Windows rewrites the CSV's line endings, its SHA-256 stops matching `metrics.json`, and the app shows a "dataset checksum" warning.

---

## Data

- **Origin unknown.** No source is recorded anywhere in the repo. Treat it as synthetic until a source is supplied.
- **Shape:** 5,000 rows × 20 columns; 4,417 with a recorded outcome.
- **Target:** `Loan_Approved` (Yes / No).
- **Columns:** `Applicant_ID`, `Applicant_Income`, `Coapplicant_Income`, `Employment_Status`, `Age`, `Marital_Status`, `Dependents`, `Credit_Score`, `Existing_Loans`, `DTI_Ratio`, `Savings`, `Collateral_Value`, `Loan_Amount`, `Loan_Term`, `Loan_Purpose`, `Property_Area`, `Education_Level`, `Gender`, `Employer_Category`, `Loan_Approved`.
- **`DTI_Ratio` is undefined.** Nothing says whether it includes the requested loan's payment. If it does, it leaks the outcome. Do not use the model for real decisions until DTI is defined and audited.

## Limitations

- **Synthetic-looking data:** evenly spread features and a clean threshold rule behind the labels. Scores this high would not carry over to real loan data.
- **Approval, not default:** the model copies past decisions, including any bias in them. It says nothing about repayment.
- **Tuned CV F1 is mildly optimistic:** it is the best of many grid points on the same folds; no nested CV was run. The single test evaluation is the unbiased estimate.
- **Uncalibrated probabilities**, and the 5:1 cost behind the cutoff is illustrative.
- **Fairness checked, not certified:** protected attributes are still inputs, and the model reproduces group gaps already in the past decisions (Property Area selection-rate ratio 0.77).
- **EDA used all labelled rows,** test rows included (descriptive only; the modelling pipeline splits before any preprocessing).

## Provenance

- **Run date:** 2026-12-07 (`metrics.json` → `run_date`).
- **Environment:** Python 3.11.9, scikit-learn 1.8.0, NumPy 2.4.3, pandas 3.0.2, SciPy 1.17.1, joblib 1.5.3, matplotlib 3.10.9, seaborn 0.13.2.
- **Seed / split:** `random_state=42`; 3,533 train / 884 test, stratified.
- **SHA-256:**
  - `loan_approval_data.csv`: `60d87e0a8566c6cabc93a35e36648dbafb824607cc2fed41bf25a6795e58e45a`
  - `loan_model.joblib`: `3eaf0455a14cf1cf6b99a2419f81ad58943bb93f31af78d0cff83ac66cab7b6f`

## Repository structure

```
├── app.py                  # Streamlit app: landing page + working model
├── train.py                # Training, selection, cutoff, test evaluation -> model + metrics
├── loan_model.joblib       # Fitted pipeline (preprocessing + Extra Trees)
├── metrics.json            # Every reported number; the app's single source of truth
├── loan_approval_data.csv  # 5,000 rows, origin unknown
├── project.ipynb           # Analysis notebook (same pipeline as train.py)
├── assets/                 # style.css (app styling) + notebook chart images
├── .streamlit/config.toml  # Dark theme
├── requirements*.txt, requirements.lock, pyproject.toml, runtime.txt, .python-version
├── .gitattributes          # Keeps CSV bytes stable for the checksum
├── MODEL_CARD.md, VISUALISATIONS.md
└── LICENSE                 # MIT
```

## License

MIT — see [LICENSE](LICENSE). Author: [Naman Kumar Agrawal](https://github.com/namankrag).
