# Visualisations — 15 plots

All numbers below come from `metrics.json` (run 2026-12-07). That run covers 4,417 labelled rows and a test set of 884, and the selected model is Extra Trees.
`project.ipynb` saves each plot as a PNG in `assets/`, and `app.py` redraws most of them in Plotly from the same data. Re-running the notebook regenerates every PNG.

Where the app shows each plot:

- **Landing** is the overview page, sections 01–04.
- **Explore** and **Performance** are the tabs of the same name on the working-model page (`?view=model`).

| # | Plot | Asset / notebook cell | In the app | Takeaway |
|---|---|---|---|---|
| 1 | Target distribution | `target_distribution.png` · cell 9 | Landing 01, Explore | 69.3% rejected / 30.7% approved. Always predicting "No" already scores 69.3% accuracy with F1 = 0, so accuracy alone flatters every model. |
| 2 | Correlation heat-map | `correlation_heatmap.png` · cell 20 | Landing 02, Explore | Credit Score (+0.494) and DTI (−0.468) are the only strong correlates. The next strongest is Applicant Income at +0.143. |
| 3 | Credit Score vs DTI with the 650 / 0.40 lines | `decision_boundary.png` · cell 21 | Landing 02, Explore | 1,251 rows fall inside the rectangle, and 83.5% of them are approved, against 9.9% outside. 76.9% of all approvals are inside, so the rectangle concentrates approvals but does not decide them. |
| 4 | Baseline model comparison | `model_comparison.png` · cell 29 | Landing 03 | Baseline CV F1: Extra Trees 0.973 and Random Forest 0.968 lead. Logistic Regression (0.744) and Naive Bayes (0.747) trail because the boundary is rule-like, not linear. |
| 5 | Confusion matrix (t = 0.55) | `confusion_matrix.png` · cell 39 | Landing 04, Performance | TN 612 / FP 0 / FN 12 / TP 260. The model approved no applicant it should have rejected, and missed 12 of 272 genuine approvals. |
| 6 | Gini feature importance | `feature_importance.png` · cell 40 | Performance | Credit Score 22.5% and DTI 20.1% lead, followed by Applicant Income 4.8%, Loan Amount 3.9%, and the two missing-value flags at about 1.5% each. Extra Trees spreads Gini importance thinly, so trust plot 14 more. |
| 7 | ROC curves, all tuned models | `roc_curves.png` · cell 42 | Landing 03, Performance | Extra Trees 0.9998, KNN 0.9997 and Random Forest 0.9992 are almost indistinguishable at the top. Naive Bayes (0.936) and Logistic Regression (0.939) are lowest. |
| 8 | Precision–recall curves, all tuned models | `pr_curves.png` · cell 44 | Performance | With 30.8% approvals in the test set, PR is the more honest view. Extra Trees keeps precision near 1 (AP 0.9995); Naive Bayes falls fastest (AP 0.866). |
| 9 | Calibration curve, selected model | `calibration_curve.png` · cell 46 | Performance | Scores are bimodal: every bin below 0.09 had 0% approvals, and the bins from 0.75 up had 99–100%. The model is under-confident in the middle (the bin averaging 0.75 was 98.9% approved). The probabilities are uncalibrated; this plot shows that, it does not fix it. |
| 10 | Threshold trade-off (out-of-fold, train) | `threshold_tradeoff.png` · cell 48 | Landing 04, Performance | 0.55 minimises 5·FP + FN (cost 123; P 0.988, R 0.947, F1 0.967). F1 alone would pick 0.45. At 0.90 precision reaches 1.000, but recall drops to 0.561. |
| 11 | Credit Score & DTI by outcome | `outcome_distributions.png` · cell 50 | Landing 02, Explore | Median Credit Score is 732 for approved vs 637 for rejected; median DTI is 0.24 vs 0.42. The distributions overlap, so neither feature decides on its own. |
| 12 | Missing values per column | `missingness.png` · cell 52 | Landing 01, Explore | 4,620 of 5,000 rows (92%) have at least one gap, with 555–602 missing per column. Imputation touches nearly every row, which is why the model gets missing-value flags for Credit Score and DTI. |
| 13 | Approval rate by band | `approval_by_band.png` · cell 54 | Landing 02, Explore | It is a step, not a slope: about 0–1% approval below a credit score of 650 or at DTI ≥ 0.40, and 44–54% elsewhere. Every band has n ≥ 668. A few noisy values outside the band edges (e.g. credit < 550) are not plotted. |
| 14 | Permutation importance (test) | `permutation_importance.png` · cell 56 | Performance | Credit Score (0.332) and DTI (0.299) dominate. Applicant Income (0.026), Employment Status (0.022) and Loan Amount (0.017) matter a little, and everything else is below 0.01. |
| 15 | Income vs Loan Amount by outcome | `income_loan_joint.png` · cell 58 | Explore | Large loans at low incomes are mostly rejected, but there is no clean ratio line. That matches the feature-engineering test, where Loan-to-Income did not help: tuned GB scored CV F1 0.930 with it and 0.938 without. |

## Rules

- Take numbers only from `metrics.json` or from a notebook output; never hard-code a metric in the app.
- Every plot is computed from the same 80/20 split (random_state 42); the test set is never used to choose anything.
- Make no fairness-compliance claim and no NPA-reduction claim. The data is synthetic.
- If a plot turns out to say nothing on this data, drop it rather than pad the count.

Dropped candidates:

- **Learning curve:** CV mean ± std per model is already in `metrics.json`.
- **SHAP:** a heavy extra dependency, and permutation importance plus the band plots already answer "what drives it".
- **A second decision-boundary plot:** it would duplicate plot 3.
