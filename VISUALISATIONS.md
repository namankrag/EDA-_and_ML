# Visualisations — 15 plots for EDA-_and_ML

Status: APPLIED 2026-11-27. All 9 new plots are in project.ipynb (section 10b), app.py (EDA tab: outcome, missingness, bands, income/loan; Model tab: ROC, PR, calibration, threshold, permutation), and assets/*.png. Curve points for ROC/PR/calibration are stored in metrics.json (`curves`) from the same train.py run; all other headline numbers are unchanged from the 2026-11-27 re-run.
- The repo files in `~/workspace/eda-ml-review/repo/` failed an execution-risk check in this session. No repo code was run, installed, loaded, or edited in this turn, and no GitHub push was made.

## Audit — what already exists (do NOT duplicate)

Assets (6): `confusion_matrix.png`, `correlation_heatmap.png`, `decision_boundary.png`, `feature_importance.png` (Gini), `model_comparison.png`, `target_distribution.png`.

App (`app.py`, 1,736 lines): approval gauge, target pie, Credit Score vs DTI scatter with 650 / 0.40 lines, categorical approval-rate bar, correlation heatmap, feature-importance bar, confusion-matrix heatmap, cutoff-simulator table.

Notebook: similar EDA/model plots; permutation importance numbers exist in `metrics.json` (`permutation_importance_test_f1_top12`) but there is no permutation-importance *asset*; ROC AUC values are mentioned in text, but there is no ROC-curve asset.

Verified single source of truth: `metrics.json` (run 2026-11-27). Selected model Gradient Boosting, tuned CV F1 0.9515, test (n=190, t=0.5) F1 0.9440, P 0.9077, R 0.9833, Acc 0.9632, ROC-AUC 0.9873, AP 0.9701, CM TN 124 / FP 6 / FN 1 / TP 59. Data: 1,000 rows, 950 labelled, Yes 298 / No 652, test approval rate 0.3158. Correlations: Credit +0.4899, DTI −0.4724.

## Chosen new plots — 9 new, total 15

| # | New plot | File | Question it answers | Takeaway (from metrics.json / verified data only) |
|---|---|---|---|---|
| 7 | ROC curves, all 7 tuned models | `assets/roc_curves.png` | Which models rank approvals above rejections, at every cutoff? | GB leads (test ROC-AUC 0.9873); all tuned models ≥0.9004; Dummy = 0.50 diagonal. Read: higher curve = better ranking, not better at t=0.5 alone. |
| 8 | Precision–Recall curves, all 7 tuned models | `assets/pr_curves.png` | At 31.6% prevalence, how much precision do we keep as recall rises? | GB AP 0.9701, well above the 0.316 prevalence baseline; KNN AP 0.7911 is weakest. Read: PR matters more than ROC here because approvals are the minority. |
| 9 | Calibration curve, tuned GB | `assets/calibration_curve.png` | When the model says 0.8, are ~80% actually approved? | To be computed at run time from test probabilities (10 bins, diagonal = perfect). Probabilities are stated uncalibrated in the repo — this plot *shows* that, it does not fix it. Do not claim calibration until the curve is computed. |
| 10 | Threshold trade-off (P/R/F1 vs cutoff) | `assets/threshold_tradeoff.png` | What do we gain/lose by moving the cutoff? | From `metrics.json` OOF table (train): at 0.50 P 0.918, R 0.987, F1 0.951, cost 5·FP+FN = 108 (minimum in the table); at 0.90 P 0.971 but R 0.420. Read: raising the cutoff buys little precision and costs most approvals. |
| 11 | Outcome distributions — Credit Score & DTI by approval | `assets/outcome_distributions.png` | How separated are approved vs rejected applicants on the two drivers? | Violin/box, Yes vs No, for Credit Score and DTI. Expected separation (correlations +0.49 / −0.47, and 83.1% approved inside the 650/0.40 rectangle vs 4.5% outside) — exact medians/IQRs to be computed at run time, not invented here. |
| 12 | Missingness map | `assets/missingness.png` | Where is data missing, and how much does it touch? | 649/1,000 rows have ≥1 missing value; exactly 50 missing per affected column (per FIX_LOG M7). Read: imputation is not a corner case here — it affects most rows, so complete-case results (GB CV 0.9637 on 306 rows) are a different, smaller subset. |
| 13 | Approval rate by band | `assets/approval_by_band.png` | Does approval rise smoothly with credit score / fall with DTI, or jump? | Binned Credit Score and DTI bands, rate + n per band. This is the binned version of the 650/0.40 rectangle (325 inside, 83.1% approved; 90.6% of approvals inside). Exact band rates to be computed at run time. |
| 14 | Permutation importance (held-out) | `assets/permutation_importance.png` | Which features actually move test F1 when shuffled? | From `metrics.json`: Credit Score 0.384±0.050, DTI 0.323±0.030, Applicant Income 0.086±0.021, Loan Amount 0.053±0.011, all others 0.000. Different from Gini — this is held-out, causal-in-the-model sense, not impurity. |
| 15 | Income vs Loan Amount, coloured by approval | `assets/income_loan_joint.png` | Do large loans relative to income get rejected? | Joint scatter + marginals, coloured Yes/No. Read with the Loan-to-Income idea: FE test showed Loan_to_Income did not help GB (tuned GB with FE 0.9393 vs 0.9515 without), so do not claim a ratio rule from this plot alone. |

Total: 6 existing + 9 new = **15 plots**.

Dropped candidates (quality over count):
- Learning curve — CV scores already in `metrics.json` (mean ± std per model); a learning curve on 760 train rows adds little and would need a fresh, expensive re-run.
- SHAP — heavy dependency, not in requirements, and permutation + partial-dependence-style band plots already answer "what drives it" honestly. Partial dependence for Credit Score / DTI is a possible follow-on, not included here.
- A second decision-boundary plot — duplicates the existing 650/0.40 asset.

## Where each plot goes

- Notebook `project.ipynb`: one new section after the model-evaluation section, one cell per plot (code in `visualisations-draft/notebook_cells.py`), savefig to `assets/<name>.png` with the existing dark style, plus 1–2 sentence interpretation under each (the takeaways above, updated with the computed numbers once run).
- `train.py`: only if a plot needs a number not in `metrics.json` — ROC/PR curve points, calibration bins, band rates, distribution medians. Compute them in `train.py` / notebook from the same 80/20 split (random_state 42) and add them to `metrics.json` first; never hard-code a new metric in the app. Threshold plot needs nothing new: it uses the existing `threshold.oof_table`.
- App `app.py`: EDA tab — plots 11, 12, 13, 15 (data plots, Plotly, `plotly_dark`, existing `style_fig()` helper, short text summary under each). Model tab — plots 7, 8, 9, 10, 14 (model plots). Use Plotly in the app; matplotlib/seaborn only for the notebook PNG assets.
- README: add a "Visualisations" list (15 total, one line each — see `visualisations-draft/README_section.md`).
- `VISUALISATIONS.md` in the repo (new, after application): same table as above, plus notebook cell / app tab / asset file for each.

## Verification required once the direct go-ahead is given

1. `python train.py` (only if metrics.json gains new keys) — exit 0, metrics reproduced exactly (test F1 0.944, ROC-AUC 0.9873, CM 124/6/1/59, model SHA unchanged unless retrained).
2. `jupyter nbconvert --to notebook --execute --inplace project.ipynb` — exit 0, 0 error cells, all 9 new PNGs written to `assets/`.
3. `python -m py_compile app.py` — OK.
4. Headless `streamlit run app.py` — `/_stcore/health` 200, main page 200, no log errors.
5. AppTest — all tabs render, every new chart present, no exceptions, no white-on-light text.
6. Visual check of the 9 new PNGs — titles, labels, legends legible on dark background; no overlapping text.
7. Update `FIX_LOG.md` with a "Visualisations 2026-11-27" section and the verification results.

## Rules carried forward

- Local only, no GitHub push.
- No invented metrics; no fairness-compliance claim; no NPA-reduction claim.
- Dark theme consistent (`plotly_dark` in app, existing dark matplotlib style in notebook).
- If a candidate plot turns out uninformative on this data when actually computed, drop it and say why in the fix log — do not pad to 15.
