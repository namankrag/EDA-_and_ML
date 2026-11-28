# LoanSense — Loan-Approval Prediction (Demonstration Prototype)

[![Live Demo](https://img.shields.io/badge/Live%20App-loan--approvals.streamlit.app-FF4B4B.svg?logo=streamlit&logoColor=white)](https://loan-approvals.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.11.9-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.8.0-F7931E.svg?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.51.0-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive-3F4F75.svg?logo=plotly&logoColor=white)](https://plotly.com/)

[![Test F1](https://img.shields.io/badge/Test%20F1-0.944-brightgreen.svg)](#model-benchmarking--evaluation)
[![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.987-brightgreen.svg)](#model-benchmarking--evaluation)
[![Accuracy](https://img.shields.io/badge/Accuracy-96.3%25-brightgreen.svg)](#model-benchmarking--evaluation)

<!-- Metric badges from metrics.json (re-run 2026-11-27): tuned Gradient Boosting,
     test F1 0.9440, ROC-AUC 0.9873, accuracy 0.9632 (n=190). Keep in sync with
     the leaderboard below. No CI badge — there is no CI in this repo. -->

> 🚀 **Live Interactive Dashboard:** **[https://loan-approvals.streamlit.app/](https://loan-approvals.streamlit.app/)**
>
> ⚠️ **Deployment status unverified:** a plain-text fetch of that URL timed out on 2026-11-27 (no HTTP status returned). It is not claimed down, only unverified — a live-browser check (including a cold start) is still needed before calling this "Production Deployed". See [Model Provenance / Reproducibility](#model-provenance--reproducibility) and [Live Deployment](#live-deployment--streamlit-cloud).

> ⚠️ **Synthetic / demo data — not validated on real loans.** This is a demonstration / portfolio prototype for loan-approval prediction on a small (possibly synthetic) dataset. It **replicates historical approval decisions**; it does not predict loan default, and nothing here supports a claim about reducing non-performing assets (NPAs).

An end-to-end Machine Learning prototype for loan-approval prediction, built on a leak-free scikit-learn pipeline and a tuned **Gradient Boosting Classifier**. On the held-out test set ($N=190$) it achieves an **$F_1$-score of 0.9440** (95% bootstrap CI 0.900–0.982), a **ROC-AUC of 0.9873** (95% bootstrap CI 0.974–0.997), **average precision 0.9701** (95% bootstrap CI 0.939–0.993), and **96.3% accuracy** (95% bootstrap CI 93.7–98.9%; Wilson 92.6–98.2%), with precision 0.9077 and recall 0.9833 at threshold 0.50. Its tuned CV $F_1$ is 0.9515 (untuned baseline CV $F_1$ 0.9325 ± 0.0201). Source: `metrics.json`, re-run 2026-11-27 — see [Model Benchmarking & Evaluation](#model-benchmarking--evaluation) and [Model Provenance / Reproducibility](#model-provenance--reproducibility).

---

## 📌 Executive Summary & Key Findings

- **Primary Predictive Drivers:** **Debt-to-Income (DTI) Ratio** (52.07%) and **Credit Score** (37.64%) together account for 89.71% (~89.7%) of the model's Gini feature importance (mean decrease in impurity). This is a share of the model's importance scores, not variance explained, and it says nothing about causal drivers.
- **Empirical Underwriting Boundary:** Approvals concentrate sharply around higher credit scores and lower DTI. Of the 950 labelled applications, 325 fall inside the rectangle Credit Score ≥ 650 and DTI ≤ 0.40; 83.1% of those inside are approved, versus 4.5% of those outside — and 90.6% of all approvals (270 of 298) fall inside the rectangle. Source: `metrics.json` (`decision_boundary_650_040`), re-run 2026-11-27.
- **Fair lending — no compliance claim:** Protected demographic attributes (`Gender`, `Property_Area`, `Marital_Status`) are model **inputs**, and no disparate-impact check exists in this repo — no approval rate by group, no demographic-parity ratio, no equal-opportunity check. Low Gini importance for a protected attribute does not prove the absence of disparate impact (proxies can encode it). The earlier compliance claim ("verifying compliance") has been removed until a real check passes. (Model/feature change is a separate, blocked decision for Naman — see REVIEW.md B4.)
- **Tree Ensembles vs. Linear Baselines:** Due to sharp orthogonal decision boundaries, **Gradient Boosting** significantly outperformed linear and distance-based models on tuned test $F_1$: GB 0.9440 vs Logistic Regression 0.7846 ($\Delta F_1 \approx +0.16$) and vs K-Nearest Neighbours 0.7130 ($\Delta F_1 \approx +0.23$). On baseline (untuned) CV $F_1$ the gaps are similar: GB 0.9325 vs LR 0.7622 ($\Delta \approx +0.17$) and vs KNN 0.6941 ($\Delta \approx +0.24$).

---

## 📊 Exploratory Data Analysis (EDA) Gallery

### 1. Empirical Decision Boundary
Visualizing historical loan decisions reveals a sharp, rule-like boundary across credit score and debt capacity:

<p align="center">
  <img src="assets/decision_boundary.png" alt="Decision Boundary" width="850"/>
</p>

### 2. Target Class Balance & Feature Correlations

<p align="center">
  <img src="assets/target_distribution.png" alt="Target Distribution" width="410"/>
  &nbsp;&nbsp;
  <img src="assets/correlation_heatmap.png" alt="Correlation Heatmap" width="460"/>
</p>

- **Target Imbalance:** 31.4% Approved ($N=298$) vs. 68.6% Rejected ($N=652$) across 950 labeled applications — that is 1,000 rows in total, of which 50 are missing the target (`Loan_Approved`).
- **Correlation Signals:** `Credit_Score` ($r = +0.49$) and `DTI_Ratio` ($r = -0.47$) show strong linear correlation with loan approval. (Exact values in `metrics.json`: +0.4899 and −0.4724.)

---

## Visualisations (15 total)

Existing (6): decision boundary · target distribution · correlation heatmap · feature importance (Gini) · model comparison · confusion matrix.

New (9), all generated from the same 2026-11-27 re-run / `metrics.json`:
- **ROC curves** — all 7 tuned models on the test set; read the AUC in the legend (GB 0.987, KNN 0.900).
- **Precision–Recall curves** — all 7 tuned models; GB AP 0.970 vs 0.316 prevalence — PR is the honest view at 31.6% approvals.
- **Calibration curve** — tuned GB on the test set, against the diagonal; probabilities are uncalibrated, this is a check.
- **Threshold trade-off** — precision / recall / F1 vs cutoff from the out-of-fold table; at 0.50, P 0.918 / R 0.987 / F1 0.951.
- **Outcome distributions** — Credit Score and DTI split by Approved / Rejected; approved are higher on credit, lower on DTI, with overlap.
- **Missingness** — missing values per column; 649/1,000 rows have at least one missing value.
- **Approval rate by band** — by Credit Score band and DTI band, with the count in each band; the jump around 650 / 0.40.
- **Permutation importance** — held-out F1 drop when shuffled; Credit Score 0.384, DTI 0.323, Income 0.086, Loan Amount 0.053, rest ~0.
- **Income vs Loan Amount** — scatter coloured by approval, with marginals; no clean ratio line.

Each chart in the notebook and in the app carries a 1–2 sentence interpretation. See `VISUALISATIONS.md` for where each plot lives and its takeaway.

---

## 🤖 Model Benchmarking & Evaluation

7 algorithms compared with 5-fold stratified CV on the 80% training split (760 rows); all 7 were then tuned with GridSearchCV and scored once on the 20% holdout (190 rows) at threshold 0.50. Source for every number below: `metrics.json` (re-run 2026-11-27). CV and test scores are labelled separately — do not mix them. All 7 models were tuned in both the stored notebook (`project.ipynb`) and the re-run (`train.py`). Model selection rule: the winner (Gradient Boosting) was selected on tuned cross-validation F1 only (`metrics.json`, `selected_model_best_cv_f1` 0.9515), never on the test set — the test set was scored once, at the end. Threshold 0.50 was chosen by minimising $5\cdot\mathrm{FP} + 1\cdot\mathrm{FN}$ on out-of-fold train predictions (`metrics.json`, `threshold.rule`); probabilities are uncalibrated.

<p align="center">
  <img src="assets/model_comparison.png" alt="Model Comparison" width="850"/>
</p>

### 🏆 Algorithmic Leaderboard — tuned models, test set at threshold 0.50 ($N=190$)

"Tuned CV F1" is each model's best GridSearchCV F1 (`metrics.json`, `tuned.*.best_cv_f1`); the test columns are that tuned model scored once on the holdout (`tuned_test_at_0.5`).

| Algorithm | Tuned CV F1 (best) | Test F1 | Test Precision | Test Recall | Test Accuracy | Test ROC-AUC | Test Avg Precision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🏆 **Gradient Boosting (Tuned)** | **0.9515** | **0.9440** | **0.9077** | **0.9833** | **96.32%** | **0.9873** | **0.9701** |
| 🌳 **Decision Tree (Tuned)** | 0.9313 | 0.9268 | 0.9048 | 0.9500 | 95.26% | 0.9746 | 0.9008 |
| 🌲 **Random Forest (Tuned)** | 0.9108 | 0.8926 | 0.8852 | 0.9000 | 93.16% | 0.9810 | 0.9412 |
| 🎯 **SVM (RBF Kernel, Tuned)** | 0.8392 | 0.8276 | 0.8571 | 0.8000 | 89.47% | 0.9582 | 0.9123 |
| 📊 **Gaussian Naive Bayes (Tuned)** | 0.7492 | 0.8070 | 0.8519 | 0.7667 | 88.42% | 0.9350 | 0.8541 |
| 📈 **Logistic Regression (Tuned)** | 0.7632 | 0.7846 | 0.7286 | 0.8500 | 85.26% | 0.9186 | 0.8385 |
| 📍 **K-Nearest Neighbors (Tuned)** | 0.7308 | 0.7130 | 0.7455 | 0.6833 | 82.63% | 0.9004 | 0.7911 |

### Baseline (untuned) CV — mean ± std, and untuned test F1 at 0.50

| Algorithm | Baseline CV F1 (mean ± std) | Baseline CV ROC-AUC (mean ± std) | Baseline (untuned) Test F1 |
| :--- | :---: | :---: | :---: |
| **Gradient Boosting** | 0.9325 ± 0.0201 | 0.9853 ± 0.0061 | 0.9355 |
| **Random Forest** | 0.9022 ± 0.0290 | 0.9818 ± 0.0065 | 0.8926 |
| **Decision Tree** | 0.8880 ± 0.0358 | 0.9171 ± 0.0248 | 0.9256 |
| **SVM (RBF Kernel)** | 0.8322 ± 0.0448 | 0.9517 ± 0.0147 | 0.8393 |
| **Logistic Regression** | 0.7622 ± 0.0452 | 0.9221 ± 0.0115 | 0.8070 |
| **Gaussian Naive Bayes** | 0.7492 ± 0.0360 | 0.9428 ± 0.0094 | 0.8070 |
| **K-Nearest Neighbors** | 0.6941 ± 0.0641 | 0.8721 ± 0.0215 | 0.6609 |

### Chosen model (tuned Gradient Boosting) — test uncertainty, $N=190$

95% intervals from `metrics.json` (`test_bootstrap_ci_95` / `test_wilson_ci_95`):

| Metric | Test value | 95% bootstrap CI | 95% Wilson CI |
| :--- | :---: | :---: | :---: |
| F1 | 0.9440 | 0.900–0.982 | — |
| Accuracy | 0.9632 | 0.937–0.989 | 0.926–0.982 |
| Precision | 0.9077 | 0.833–0.971 | 0.813–0.957 |
| Recall | 0.9833 | 0.945–1.000 | 0.911–0.997 |
| ROC-AUC | 0.9873 | 0.974–0.997 | — |
| Average precision | 0.9701 | 0.939–0.993 | — |

("—" means `metrics.json` provides no interval of that type for that metric.)

---

## 🔍 Model Explainability & Holdout Test Matrix

<p align="center">
  <img src="assets/feature_importance.png" alt="Feature Importance" width="480"/>
  &nbsp;&nbsp;
  <img src="assets/confusion_matrix.png" alt="Confusion Matrix" width="390"/>
</p>

- **Confusion Matrix on Held-Out Test Set ($N=190$), tuned Gradient Boosting at threshold 0.50** (source: `metrics.json`, `test_confusion_matrix`):
  - **True Negatives:** $124$ (Correct Rejections)
  - **True Positives:** $59$ (Correct Approvals)
  - **False Positives:** $6$ (Type I Error)
  - **False Negatives:** $1$ (Type II Error)
  - Check: precision $= 59/(59+6) = 0.9077$, recall $= 59/(59+1) = 0.9833$, $F_1 = 0.9440$, accuracy $= (124+59)/190 = 0.9632$ — exactly the leaderboard row above.

---

## 🖥️ Interactive Web Application (`app.py`)

> 🌐 **Try it live:** **[https://loan-approvals.streamlit.app/](https://loan-approvals.streamlit.app/)** (deployment claimed, not verified live — see the note at the top of this README)

The included **Streamlit Web Application** is a demonstration / portfolio prototype for exploring the model and the data — it is not a production underwriting system:

```mermaid
flowchart TD
    UI["Web Dashboard (app.py)"]
    
    subgraph Tabs ["Dashboard Modules"]
        T1["🎯 Demo Predictor<br/>• 1-Click Persona Presets<br/>• Approval-Probability Gauge<br/>• Risk-Factor Checklists"]
        T2["📊 Interactive EDA Hub<br/>• Interactive Donut & Scatter Plots<br/>• Categorical Drill-Downs<br/>• Correlation Heatmaps"]
        T3["🤖 Model Governance<br/>• Algorithm Leaderboard<br/>• Gini Feature Importance<br/>• Cutoff Sensitivity Simulator"]
        T4["💼 About & governance<br/>• Summary and limits"]
    end
    
    UI --> Tabs
```

---

## 🛠️ Architecture & Pipeline Design

```mermaid
flowchart LR
    CSV["loan_approval_data.csv"] --> Pipeline["Scikit-Learn Pipeline"]
    
    subgraph Trans ["ColumnTransformer"]
        direction TB
        N["Numeric Pipeline<br/>• Median Imputer<br/>• StandardScaler"]
        C["Categorical Pipeline<br/>• Mode Imputer<br/>• OneHotEncoder"]
    end
    
    Pipeline --> Trans
    Trans --> GB["GradientBoostingClassifier<br/>(lr=0.03, depth=2, n_est=200, subsample=1.0)"]
    GB --> Joblib["loan_model.joblib"]
    Joblib --> App["app.py (Streamlit UI)"]
```

---

## 🚀 Quick Start Guide

**Prerequisites:** Python **3.11.9** (see `.python-version`; `pyproject.toml` requires `>=3.11,<3.12`). Check with `python --version` — if it reports 3.12+ or 3.10, install Python 3.11.9 first (e.g. via [python.org](https://www.python.org/downloads/) or `pyenv install 3.11.9`).

### 1. Clone the repository
```bash
git clone https://github.com/namankrag/EDA-_and_ML.git
cd EDA-_and_ML
```
(The repository is public at https://github.com/namankrag/EDA-_and_ML, branch `main`, commit `c7dd2f8` at the time of this review — verified by fetching the GitHub page on 2026-11-27. A clean-clone test was run on 2026-11-27 in `/tmp/eda-clean` and reproduced the run — see [Model Provenance / Reproducibility](#model-provenance--reproducibility).)

### 2. Create and activate a virtual environment
```bash
python -m venv .venv
# macOS / Linux:
source .venv/bin/activate
# Windows (PowerShell):
# .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 3. Install dependencies
```bash
# App only (what Streamlit Cloud installs):
pip install -r requirements.txt
# Notebook + dev tools as well (matplotlib, seaborn, jupyter, ipykernel):
pip install -r requirements-dev.txt
```
All direct dependencies are pinned exactly (`==`) in `requirements.txt` (app) and `requirements-dev.txt` (notebook/dev). `scipy` is a direct dependency, pinned `scipy==1.16.3` in `requirements.txt` (and `pyproject.toml`); `train.py` and `project.ipynb` import `scipy.stats.norm` for the Wilson 95% CI z-value (`norm.ppf(0.975)` in `train.py:279` and in the notebook's `wilson()`). See the comment at the top of `requirements.txt`. `requirements.lock` is the verified resolved set: the real `pip freeze` (131 lines) from the clean-venv install on 2026-11-27 — see its header.

### 4. Launch the Interactive Dashboard
```bash
streamlit run app.py
```
Then open the URL Streamlit prints (usually http://localhost:8501). The app expects `loan_model.joblib` and `loan_approval_data.csv` in the repository root, next to `app.py`.

### UI / theme (redesign 2026-11-27)
Dark, flat ledger design: brass `#C9A227` is the single accent, Fraunces/Inter/IBM Plex Mono type, no gradients. The theme is set in `.streamlit/config.toml` (`primaryColor #C9A227`, background `#101418`); all component styling lives in `assets/style.css`, loaded by `app.py` — no inline `<style>` block remains. The sidebar is removed: presets sit at the top of the Predict tab and the single approval cutoff lives in a strip above the tabs. No number, metric, chart datum, threshold or model behaviour changed in the redesign; `metrics.json` is still the single source of truth. The app is designed for the dark theme — Streamlit's viewer-side Light-mode toggle cannot be disabled from the repo, so Light mode is untested and unsupported. Full change log, conflict resolutions and verification results: `UI_REDESIGN.md` in the review folder (`~/workspace/eda-ml-review/`).

### 5. Open the Jupyter Notebook
```bash
jupyter notebook project.ipynb
```
(This step requires the notebook/dev install in step 3 above — `jupyter` is not in the app-only `requirements.txt`.)
**Kernel:** the notebook's stored kernelspec is now the standard `python3` kernel (display name "Python 3"), so it runs in any fresh clone with Jupyter installed. As an optional note only, a named kernel can still be created from inside your activated venv with:
```bash
python -m ipykernel install --user --name machine_learning --display-name "Python (.venv)"
```
and selected in Jupyter — this is not required. To re-run the notebook end-to-end, use **Kernel → Restart & Run All** — that is also the retraining step; see [Model Provenance / Reproducibility](#model-provenance--reproducibility).

---

## ☁️ Live Deployment & Streamlit Cloud

- 🌐 **Live App (claimed, not verified live):** **[https://loan-approvals.streamlit.app/](https://loan-approvals.streamlit.app/)** — a plain-text fetch of this URL timed out on 2026-11-27 with no HTTP status. It is not claimed down, only unverified. Do not treat the link as proof the app is up until a live-browser check (including a cold start — Community Cloud apps sleep after inactivity) confirms it.

### Deploying Your Own Instance

**Required files in the repository root** (the app loads them script-relative via `Path(__file__).parent`, so they must sit next to `app.py` regardless of the working directory): `app.py`, `loan_model.joblib`, `loan_approval_data.csv`, `requirements.txt`. Also commit `.python-version` / `runtime.txt` (Python 3.11.9) and `pyproject.toml` so the deploy environment matches local development. No secrets or environment variables are needed — the app reads no `.env` file and needs no API keys.

1. Push the repository to GitHub (branch `main`).
2. Sign in at [share.streamlit.io](https://share.streamlit.io/) with GitHub — note this lands on the Community Cloud sign-in page, not a deploy page. For the deploy flow itself, follow the official docs: [Deploy your app on Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).
3. Click **"Create app"** → **"Yup, I have an app"**, then fill in the repository (`namankrag/EDA-_and_ML`), branch (`main`), and **Main file path** (`app.py`). Optionally choose a subdomain under **App URL**.
4. **Python version:** open **Advanced settings** and select **Python 3.11** (this project pins Python 3.11.9; Community Cloud's default is newer — see the deploy docs linked above). `requirements.txt` is installed as-is, so the pinned versions (`streamlit==1.51.0`, `scikit-learn==1.8.0`, etc.) are what the deployed app gets.
5. Click **Deploy** and watch the build logs in the right-hand panel.

**Verify after deploy:** open the deployed `*.streamlit.app` URL in a fresh browser session, wait out any cold start, and check that (a) the predictor loads (no startup error page), (b) all four tabs render, and (c) a prediction can be submitted. If the app sleeps after ~12 hours of no traffic, a visitor wakes it with one click — that first load will be slow. After any push to `main`, Streamlit Cloud redeploys automatically; a change to `requirements.txt` takes a few extra minutes to reinstall.

---

## 📦 Data

- **Source / origin: unknown.** No source URL, citation, or collection description exists anywhere in the repo, and none is invented here. The dataset's origin is **not stated** — it may be synthetic or borrowed; treat it as origin-unknown until Naman supplies a source.
- **Shape:** 1,000 rows (950 with a labelled outcome; 50 missing the target) × 20 columns.
- **Target:** `Loan_Approved` — Yes 298 / No 652 / blank 50 (31.4% approved among labelled rows).
- **Columns:** `Applicant_ID`, `Applicant_Income`, `Coapplicant_Income`, `Employment_Status`, `Age`, `Marital_Status`, `Dependents`, `Credit_Score`, `Existing_Loans`, `DTI_Ratio`, `Savings`, `Collateral_Value`, `Loan_Amount`, `Loan_Term`, `Loan_Purpose`, `Property_Area`, `Education_Level`, `Gender`, `Employer_Category`, `Loan_Approved`.
- **Missingness:** exactly 50 rows (5%) are missing in **every** column; 649/1,000 rows have at least one missing value. Investigated in notebook cell 6: missingness-vs-target, pairwise overlap, and a complete-case sensitivity check. The pattern is suspiciously regular (exactly 50/column); MCAR-by-construction cannot be proven, so MAR is assumed for the imputation. Complete-case sensitivity: GB CV F1 0.9637 ± 0.0210 on 306 complete-case rows vs 0.9325 ± 0.0201 with imputation — different subsets, so the two are not directly comparable. See Limitations.
- **Key undefined field:** `DTI_Ratio` — the single most important feature — is never defined anywhere in the repo (is it pre-existing debt / income, or does it include the requested loan's payment?). A leakage checklist exists in notebook cell 0 (M12): no post-decision column was found by name inspection, but the DTI definition is still undetermined — if DTI were computed using the requested loan's payment it would leak, so leakage through DTI cannot be ruled out. Do not use this model for real decisions until DTI is defined and audited.

## ⚠️ Limitations

Carried over from the notebook's own §10 conclusion — the README previously omitted these:

- **The data looks synthetic:** evenly spread features, no outliers (0 IQR-outliers for every numeric column), and a clean threshold-style rule behind the labels. A real loan dataset would be messier, so these scores would **not carry over** to real data.
- **Small test set:** 950 labelled rows is small, so the test metrics have wide error bars (test set N=190, 60 approvals). Small differences between models are within noise.
- **Threshold, not costed in money terms:** the re-run chose threshold 0.50 by minimising $5\cdot\mathrm{FP} + 1\cdot\mathrm{FN}$ on out-of-fold train predictions (`metrics.json`, `threshold.rule`); probabilities are uncalibrated, and there is no cost/benefit analysis of false approvals vs false rejections in monetary terms.
- **Target is approval, not default:** the model replicates historical approval decisions. There is no repayment/default column, so nothing here can speak to NPAs or credit risk in the real world, and automating past approvals also automates past underwriters' biases.
- **Missingness examined, mechanism unproven:** ~65% of rows needed imputation; notebook cell 6 investigates the pattern (50/column, 649/1,000 rows, missingness-vs-target, pairwise overlap) plus a complete-case sensitivity check (GB CV F1 0.9637 ± 0.0210 on 306 complete-case rows vs 0.9325 ± 0.0201 imputed), but MCAR-by-construction cannot be proven and MAR is assumed, not established.
- **No fairness check:** protected attributes are model inputs and no disparate-impact analysis exists (see Executive Summary).
- **`best_score_` is mildly optimistic:** it is the best of many grid points on the same CV splits, and no nested CV was run — so the tuned CV F1 (0.9515) is not an unbiased estimate of the tuned model's skill.
- **EDA used all 950 labelled rows, including test rows** (descriptive only; the modelling pipeline itself is leak-free, split before preprocessing).

## 🔁 Model Provenance / Reproducibility

- **Training date:** 2026-11-27 — the re-run date recorded in `metrics.json` (`run_date`). `metrics.json` also records `model_sha256` for the re-run artefact; verify the committed `loan_model.joblib` against it with the `sha256sum` check below (verified in the clean-clone run on 2026-11-27: model SHA identical, `ef665004…be30d`).
- **Training environment (re-run, from `metrics.json` `versions`):** Python 3.12.3, scikit-learn 1.8.0, NumPy 2.2.6, pandas 2.3.3, SciPy 1.16.3, joblib 1.5.2, matplotlib 3.10.7, seaborn 0.13.2. Note the Python mismatch: the re-run ran under Python 3.12.3 in the VM, while this repo targets Python 3.11.9 (`.python-version` / `runtime.txt`, `pyproject.toml` requires `>=3.11,<3.12`). Re-exporting under 3.11.9 has not been done — the 3.12.3 environment is recorded here as it ran, not as the target.
- **Seed / split:** `random_state=42` throughout; 80/20 stratified split (`train_test_split`, `stratify=y`) — 760 train / 190 test rows.
- **Tuned hyperparameters (`best_params_`, from `metrics.json` `tuned.*.best_params` — full, untruncated):**
  - **Gradient Boosting (chosen model):** `model__learning_rate: 0.03`, `model__max_depth: 2`, `model__n_estimators: 200`, `model__subsample: 1.0` (best CV F1 0.9515)
  - **Decision Tree:** `model__ccp_alpha: 0.005`, `model__max_depth: 6`, `model__min_samples_split: 2` (best CV F1 0.9313)
  - **Random Forest:** `model__max_depth: None`, `model__min_samples_leaf: 1`, `model__n_estimators: 600` (best CV F1 0.9108)
  - **Logistic Regression:** `model__C: 100`, `model__class_weight: "balanced"` (best CV F1 0.7632)
  - **KNN:** `model__n_neighbors: 9`, `model__weights: "uniform"` (best CV F1 0.7308)
  - **SVM (rbf):** `model__C: 10`, `model__gamma: "scale"` (best CV F1 0.8392)
  - **Naive Bayes:** `model__var_smoothing: 1e-09` (best CV F1 0.7492)
  - The architecture diagram's `lr=0.03, depth=2, n_est=200` is now confirmed by the Gradient Boosting row above (plus `subsample=1.0`).
- **Metrics:** all headline metrics on this page are from `metrics.json` (re-run 2026-11-27, the single source of truth) — intro, leaderboard (tuned test + baseline CV), and confusion matrix. The earlier "unverified/disputed" warning on those numbers is removed because they are now replaced from `metrics.json`; it was not removed for the live deployed URL, which is still unverified (see the note at the top of this README).
- **Retraining:** retrain with `python train.py` (writes `loan_model.joblib` and `metrics.json`), or by running `project.ipynb` top-to-bottom (**Kernel → Restart & Run All**), which writes `loan_model.joblib`. After retraining, update this section (date, versions, `best_params_`, hashes) and the leaderboard from the new `metrics.json`.
- **File hashes (SHA-256, from `metrics.json`, re-run 2026-11-27):**
  - `loan_approval_data.csv`: `7045ee59aa3866972e639f3aa04a885286d82da1102f519037d3e4db57b7ec99`
  - `loan_model.joblib`: `ef665004760f80b5827fea38b752a987e499e0a5b2c8a11b975c26f4325be30d`
  - Verify with `sha256sum loan_approval_data.csv loan_model.joblib` and compare; a mismatch means the file is not the re-run artefact. (The data hash is unchanged from the A3 review; the model hash changed with the re-export, as expected.)
- **Verification run 2026-11-27 (direct authorisation):** clean venv, Python 3.12.3; `pip install -r requirements-dev.txt` exit 0; `pip check` clean ("No broken requirements found"); clean clone in `/tmp/eda-clean`, where `python train.py` exited 0 and reproduced test F1 0.9440, ROC-AUC 0.9873, CM TN 124 / FP 6 / FN 1 / TP 59 and tuned CV F1 0.9515, with model SHA `ef665004…be30d` and data SHA `7045ee59…ec99` identical; notebook `nbconvert --execute` exit 0 (44 cells at that time, 0 errors — the notebook is now 63 cells after the visualisation expansion and was re-verified with `nbconvert --execute` exit 0, 0 errors, with metrics/model SHA identical); isolated `joblib.load` passed, re-scoring the holdout at accuracy 0.9632 / F1 0.9440; headless Streamlit health check 200. The clone URL above was verified by fetching the public GitHub repo page, which confirms the repo exists at `namankrag/EDA-_and_ML`, branch `main`, commit `c7dd2f8`.

## 📁 Repository Structure

```
├── app.py                   # Streamlit Web Dashboard (demonstration / portfolio prototype)
├── loan_model.joblib        # Serialized Scikit-Learn Pipeline (Preprocessor + GradientBoosting)
├── loan_approval_data.csv   # Loan Adjudication Dataset — 1,000 rows (950 with a labelled outcome; 50 missing the target); origin unknown, see Data section
├── project.ipynb            # End-to-end ML lifecycle notebook (EDA, training, validation, tuning)
├── requirements.txt         # App (runtime) dependencies, all pinned
├── requirements-dev.txt     # Notebook / dev dependencies (includes requirements.txt)
├── requirements.lock         # Verified `pip freeze` (131 lines, 2026-11-27) — see its header
├── pyproject.toml           # Project metadata; requires-python >=3.11,<3.12; license MIT
├── .python-version          # 3.11.9
├── runtime.txt              # python-3.11.9 (Streamlit Cloud)
├── .gitignore               # Standard Python ignores (.venv/, __pycache__/, .ipynb_checkpoints/, secrets)
├── LICENSE                  # MIT License
├── assets/                  # High-resolution dark-mode visual assets
│   ├── decision_boundary.png
│   ├── target_distribution.png
│   ├── correlation_heatmap.png
│   ├── model_comparison.png
│   ├── feature_importance.png
│   ├── confusion_matrix.png
│   ├── roc_curves.png
│   ├── pr_curves.png
│   ├── calibration_curve.png
│   ├── threshold_tradeoff.png
│   ├── outcome_distributions.png
│   ├── missingness.png
│   ├── approval_by_band.png
│   ├── permutation_importance.png
│   └── income_loan_joint.png
└── README.md                # Project documentation & portfolio presentation
```

---

## 📜 License & Acknowledgments

**License:** MIT — see the [LICENSE](LICENSE) file. (MIT was chosen in Wave A3 as the safe default for a portfolio project; Naman can change it — if he does, update this line, `pyproject.toml`, and the `LICENSE` file together.)

**Author:** [Naman Kumar Agrawal](https://github.com/namankrag) — https://github.com/namankrag

**Contributing:** no contributions are accepted at this time — please open an issue on GitHub instead. (One-line pointer; there is no `CONTRIBUTING.md`.)

Developed for portfolio presentation and loan-approval prediction demonstration. Built with Python, Scikit-Learn, Streamlit, and Plotly.
