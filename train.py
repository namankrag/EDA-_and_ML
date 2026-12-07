#!/usr/bin/env python3
"""Reproducible training script for the Loan Approval Prediction project (Wave A1).

Same 80/20 stratified split (random_state=42), CV-based model selection,
out-of-fold 5:1-cost threshold rule and single test evaluation as
project.ipynb, including the Credit_Score / DTI_Ratio missing-value
indicators and the Extra Trees candidate. Both produce the same
loan_model.joblib (same SHA-256) and metrics.json.

Usage (from the repo root, in the project venv):
    python train.py
Writes: loan_model.joblib, metrics.json
Does NOT touch README.md or app.py.
"""
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from scipy.stats import norm
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             classification_report,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_predict, cross_validate,
                                     train_test_split)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

BASE = Path(__file__).resolve().parent
# Pinned to the committed run date (2026-11-27) so re-runs reproduce the
# committed metrics.json byte-identically on any date; it records the
# committed run, not a later re-run's calendar date (m-5, Wave 2).
RUN_DATE = "2026-12-07"
RANDOM_STATE = 42

# ---------------------------------------------------------------- data
DATA_PATH = BASE / "loan_approval_data.csv"
DATA_SHA256 = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
df_raw = pd.read_csv(DATA_PATH)
assert set(df_raw["Loan_Approved"].dropna().unique()) <= {"Yes", "No"}
assert int(df_raw.duplicated().sum()) == 0
df = df_raw.dropna(subset=["Loan_Approved"]).reset_index(drop=True).drop(columns="Applicant_ID")
df["Loan_Approved"] = (df["Loan_Approved"] == "Yes").astype(int)
num_cols = df.select_dtypes(include="number").drop(columns="Loan_Approved").columns.tolist()
cat_cols = df.select_dtypes(exclude="number").columns.tolist()
X, y = df.drop(columns="Loan_Approved"), df["Loan_Approved"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

# ---------------------------------------------------------------- pipeline
num_pipe = Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler())])
cat_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                     ("onehot", OneHotEncoder(drop="if_binary", handle_unknown="ignore"))])
# Missing Credit_Score / DTI_Ratio get a 0/1 flag: the median credit score
# sits next to the 650 boundary, so without the flag an unknown score looks
# borderline (out-of-fold error rate 7.9% on those rows vs 1.6% elsewhere).
KEY_MISSING = ["Credit_Score", "DTI_Ratio"]
preprocess = ColumnTransformer([("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols),
                                ("miss", MissingIndicator(features="all"), KEY_MISSING)])
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
SCORING = {"accuracy": "accuracy", "precision": "precision", "recall": "recall",
           "f1": "f1", "roc_auc": "roc_auc", "average_precision": "average_precision"}

def evaluate(pipe, X_, y_):
    res = cross_validate(pipe, X_, y_, cv=cv, scoring=SCORING)
    return ({s: (float(res[f"test_{s}"].mean()), float(res[f"test_{s}"].std()))
             for s in SCORING}, res)

def add_features(data):
    data = data.copy()
    data["Total_Income"] = data["Applicant_Income"] + data["Coapplicant_Income"]
    data["Loan_to_Income"] = data["Loan_Amount"] / (data["Total_Income"] + 1)
    data["Loan_to_Collateral"] = data["Loan_Amount"] / (data["Collateral_Value"] + 1)
    # Loan_Term pre-imputation: NaN -> NaN Monthly_Payment, filled by median imputer.
    data["Monthly_Payment"] = data["Loan_Amount"] / data["Loan_Term"]
    return data

num_cols_fe = num_cols + ["Total_Income", "Loan_to_Income", "Loan_to_Collateral", "Monthly_Payment"]
preprocess_fe = ColumnTransformer([("num", num_pipe, num_cols_fe), ("cat", cat_pipe, cat_cols),
                                   ("miss", MissingIndicator(features="all"), KEY_MISSING)])
def fe_pipe(clf):
    return Pipeline([("add_features", FunctionTransformer(add_features, validate=False)),
                     ("prep", preprocess_fe), ("model", clf)])

# ---------------------------------------------------------------- baseline CV
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Naive Bayes": GaussianNB(),
    "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    "SVM (rbf)": SVC(probability=True, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE),
    "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    "Extra Trees": ExtraTreesClassifier(n_estimators=500, random_state=RANDOM_STATE, n_jobs=-1),
}
baseline_cv, baseline_raw = {}, {}
for name, clf in models.items():
    baseline_cv[name], baseline_raw[name] = evaluate(
        Pipeline([("prep", preprocess), ("model", clf)]), X_train, y_train)
baseline_cv["Dummy (most_frequent)"], baseline_raw["Dummy (most_frequent)"] = evaluate(
    Pipeline([("prep", preprocess), ("model", DummyClassifier(strategy="most_frequent"))]),
    X_train, y_train)

# ---------------------------------------------------------------- feature engineering
fe_cv, fe_paired = {}, {}
for name in ["Logistic Regression", "Random Forest", "Gradient Boosting"]:
    _, raw_fe = evaluate(fe_pipe(models[name]), X_train, y_train)
    diff = raw_fe["test_f1"] - baseline_raw[name]["test_f1"]
    fe_cv[name] = (float(raw_fe["test_f1"].mean()), float(raw_fe["test_f1"].std()))
    fe_paired[name] = (float(diff.mean()), float(diff.std()))
cc_mask = ~X_train.isnull().any(axis=1)
_, raw_cc = evaluate(Pipeline([("prep", preprocess),
                               ("model", GradientBoostingClassifier(random_state=RANDOM_STATE))]),
                     X_train[cc_mask], y_train[cc_mask])
gs_fe = GridSearchCV(fe_pipe(GradientBoostingClassifier(random_state=RANDOM_STATE)),
                     {"model__n_estimators": [100, 200],
                      "model__learning_rate": [0.03, 0.1], "model__max_depth": [2, 3]},
                     cv=cv, scoring="f1", n_jobs=-1)
gs_fe.fit(X_train, y_train)

# ---------------------------------------------------------------- tuning (widened grids)
grids = {
    "Decision Tree": (DecisionTreeClassifier(random_state=RANDOM_STATE),
                      {"model__max_depth": [3, 4, 5, 6, 8, 10],
                       "model__min_samples_split": [2, 10, 20, 40],
                       "model__ccp_alpha": [0, 0.001, 0.005, 0.01]}),
    "Random Forest": (RandomForestClassifier(random_state=RANDOM_STATE),
                      {"model__n_estimators": [200, 400, 600],
                       "model__max_depth": [4, 6, 10, None],
                       "model__min_samples_leaf": [1, 2, 5]}),
    "Gradient Boosting": (GradientBoostingClassifier(random_state=RANDOM_STATE),
                          {"model__n_estimators": [100, 200, 300],
                           "model__learning_rate": [0.03, 0.05, 0.1],
                           "model__max_depth": [2, 3, 4], "model__subsample": [0.8, 1.0]}),
    "Logistic Regression": (LogisticRegression(max_iter=1000),
                            {"model__C": [0.01, 0.1, 1, 10, 100],
                             "model__class_weight": [None, "balanced"]}),
    "KNN": (KNeighborsClassifier(),
            {"model__n_neighbors": [3, 5, 7, 9, 11], "model__weights": ["uniform", "distance"]}),
    "SVM (rbf)": (SVC(probability=True, random_state=RANDOM_STATE),
                  {"model__C": [0.1, 1, 10], "model__gamma": ["scale", "auto"]}),
    "Naive Bayes": (GaussianNB(), {"model__var_smoothing": [1e-9, 1e-8, 1e-7]}),
    "Extra Trees": (ExtraTreesClassifier(random_state=RANDOM_STATE, n_jobs=-1),
                    {"model__n_estimators": [300, 600],
                     "model__max_features": ["sqrt", 0.3],
                     "model__min_samples_leaf": [1, 2],
                     "model__class_weight": [None, "balanced_subsample"]}),
}
tuned = {}
for name, (clf, grid) in grids.items():
    gs = GridSearchCV(Pipeline([("prep", preprocess), ("model", clf)]),
                      grid, cv=cv, scoring="f1", n_jobs=-1)
    gs.fit(X_train, y_train)
    tuned[name] = gs
    print(f"{name}: best_cv_f1={gs.best_score_:.4f} best_params={gs.best_params_}")

# ---------------------------------------------------------------- selection + OOF threshold
best_cv_name = max(tuned, key=lambda n: tuned[n].best_score_)
best_model = tuned[best_cv_name]
fe_wins = float(gs_fe.best_score_) > float(tuned["Gradient Boosting"].best_score_)
print(f"selected on CV: {best_cv_name} best_cv_f1={best_model.best_score_:.4f}")
oof_proba = cross_val_predict(best_model.best_estimator_, X_train, y_train,
                              cv=cv, method="predict_proba")[:, 1]
oof_rows = []
for t in np.arange(0.05, 0.96, 0.05):
    p = (oof_proba >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_train, p).ravel()
    oof_rows.append({"threshold": round(float(t), 2),
                     "precision": tp / (tp + fp) if tp + fp else 0.0,
                     "recall": tp / (tp + fn) if tp + fn else 0.0,
                     "f1": f1_score(y_train, p, zero_division=0),
                     "FP": int(fp), "FN": int(fn), "cost_5to1": int(5 * fp + fn)})
cost_min_row = min(oof_rows, key=lambda r: (r["cost_5to1"], -r["f1"]))
f1_max_row = max(oof_rows, key=lambda r: (r["f1"], -r["cost_5to1"]))
CHOSEN_THRESHOLD = float(cost_min_row["threshold"])
print(f"chosen threshold (min 5:1 OOF cost): {CHOSEN_THRESHOLD}")

# ---------------------------------------------------------------- single test evaluation
def test_metrics(y_true, proba, threshold):
    p = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, p).ravel()
    return {"threshold": threshold, "accuracy": accuracy_score(y_true, p),
            "precision": precision_score(y_true, p, zero_division=0),
            "recall": recall_score(y_true, p, zero_division=0),
            "f1": f1_score(y_true, p, zero_division=0),
            "roc_auc": roc_auc_score(y_true, proba),
            "average_precision": average_precision_score(y_true, proba),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}

chosen_proba = best_model.predict_proba(X_test)[:, 1]
chosen_test = test_metrics(y_test, chosen_proba, CHOSEN_THRESHOLD)
chosen_test_05 = test_metrics(y_test, chosen_proba, 0.5)
print("chosen model test:", chosen_test)
print(classification_report(y_test, (chosen_proba >= CHOSEN_THRESHOLD).astype(int),
                            target_names=["Rejected", "Approved"]))

base_test = {}
for name, clf in list(models.items()) + [("Dummy (most_frequent)",
                                          DummyClassifier(strategy="most_frequent"))]:
    pipe = Pipeline([("prep", preprocess), ("model", clf)])
    pipe.fit(X_train, y_train)
    base_test[name] = test_metrics(y_test, pipe.predict_proba(X_test)[:, 1], 0.5)
tuned_test = {n: test_metrics(y_test, gs.predict_proba(X_test)[:, 1], 0.5)
              for n, gs in tuned.items()}

def _f4(x):
    return round(float(x), 4)

# ---------------------------------------------------------------- curves for plots (new visualisations)
# Curve points for all tuned models on the TEST set, downsampled to <=60
# points each so metrics.json stays small. Computed from the same single
# test pass as tuned_test above; no new fitting, no test-set selection.
# Uses _f4 (defined above at line ~208), NOT _f (defined later) — the
# block is valid as written; do not "fix" it by removing these keys (N1, Wave 2 re-check).
def _downsample(xs, ys, n=60):
    xs = np.asarray(xs, dtype=float); ys = np.asarray(ys, dtype=float)
    if len(xs) <= n:
        return [round(float(v), 4) for v in xs], [round(float(v), 4) for v in ys]
    idx = np.unique(np.linspace(0, len(xs) - 1, n).astype(int))
    return [round(float(xs[i]), 4) for i in idx], [round(float(ys[i]), 4) for i in idx]

_curves = {"roc": {}, "pr": {}}
for _name, _gs in tuned.items():
    _p = _gs.predict_proba(X_test)[:, 1]
    _fpr, _tpr, _ = roc_curve(y_test, _p)
    _fx, _fy = _downsample(_fpr, _tpr)
    _curves["roc"][_name] = {"fpr": _fx, "tpr": _fy,
                             "roc_auc": _f4(roc_auc_score(y_test, _p))}
    _prec, _rec, _ = precision_recall_curve(y_test, _p)
    _px, _py = _downsample(_rec, _prec)
    _curves["pr"][_name] = {"recall": _px, "precision": _py,
                            "average_precision": _f4(average_precision_score(y_test, _p))}
_frac, _mean = calibration_curve(y_test, chosen_proba, n_bins=10, strategy="quantile")
_curves["calibration_gb"] = {"mean_predicted": [round(float(v), 4) for v in _mean],
                             "observed_rate": [round(float(v), 4) for v in _frac]}
# Band rates + distribution summaries + missingness, all from the labelled frame.
def _band(col, bins, labels):
    _tmp = df.copy()
    _tmp["_band"] = pd.cut(_tmp[col], bins=bins, labels=labels)
    _g = _tmp.groupby("_band", observed=True)["Loan_Approved"].agg(["mean", "count"])
    return [{"band": str(k), "approval_rate": _f4(v["mean"]), "n": int(v["count"])}
            for k, v in _g.iterrows()]
_bands = {
    "credit_score": _band("Credit_Score", [550, 600, 650, 700, 750, 800],
                          ["550-599", "600-649", "650-699", "700-749", "750-799"]),
    "dti": _band("DTI_Ratio", [0.10, 0.20, 0.30, 0.40, 0.50, 0.61],
                 ["0.10-0.19", "0.20-0.29", "0.30-0.39", "0.40-0.49", "0.50-0.60"]),
}
_outcome = {}
for _col in ["Credit_Score", "DTI_Ratio"]:
    _outcome[_col] = {
        str(_k): {"median": _f4(_v.median()), "q1": _f4(_v.quantile(0.25)), "q3": _f4(_v.quantile(0.75))}
        for _k, _v in df.groupby("Loan_Approved")[_col]}
_missing = {"rows_with_any_missing": int(df_raw.isnull().any(axis=1).sum()),
            "per_column": {k: int(v) for k, v in df_raw.isnull().sum().items() if v > 0}}

# Bootstrap + Wilson CIs for the chosen model.
rng = np.random.default_rng(RANDOM_STATE)
n_test = len(y_test)
boot = {k: [] for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]}
for _ in range(2000):
    idx = rng.integers(0, n_test, n_test)
    if y_test.iloc[idx].sum() in (0, n_test):
        continue
    m = test_metrics(y_test.iloc[idx], chosen_proba[idx], CHOSEN_THRESHOLD)
    for k in boot:
        boot[k].append(m[k])
boot_ci = {k: (round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3))
           for k, v in boot.items()}

def wilson(k, n, z=None):
    # z is the 97.5% quantile of the standard normal, via scipy (M-C, Wave 2):
    # norm.ppf(0.975) = 1.959964, so the rounded 3-dp CIs are identical to z=1.96.
    if z is None:
        z = float(norm.ppf(0.975))
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m_ = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (round(float((c - m_) / d), 3), round(float((c + m_) / d), 3))
ct = chosen_test
wilson_ci = {"accuracy": wilson(ct["tp"] + ct["tn"], n_test),
             "precision": wilson(ct["tp"], ct["tp"] + ct["fp"]),
             "recall": wilson(ct["tp"], ct["tp"] + ct["fn"])}

# ---------------------------------------------------------------- importance
fitted = best_model.best_estimator_
feat_names = fitted.named_steps["prep"].get_feature_names_out()
est = fitted.named_steps["model"]
if hasattr(est, "feature_importances_"):
    imp = pd.Series(est.feature_importances_, index=feat_names)
elif hasattr(est, "coef_"):
    imp = pd.Series(np.abs(est.coef_[0]), index=feat_names)
else:
    X_test_enc = fitted.named_steps["prep"].transform(X_test)
    if hasattr(X_test_enc, "toarray"):
        X_test_enc = X_test_enc.toarray()
    perm_enc = permutation_importance(
        est, X_test_enc, y_test, n_repeats=10, random_state=RANDOM_STATE, scoring="f1", n_jobs=-1
    )
    imp = pd.Series(np.maximum(perm_enc.importances_mean, 0.0), index=feat_names)
imp = imp.sort_values(ascending=False)
imp_total = imp.sum()
share_pct = (imp / imp_total * 100).round(2) if imp_total > 0 else pd.Series(0.0, index=imp.index)
imp_table = pd.DataFrame({"importance": imp, "share_pct": share_pct})
perm = permutation_importance(fitted, X_test, y_test, n_repeats=10,
                              random_state=RANDOM_STATE, scoring="f1", n_jobs=-1)
perm_table = pd.DataFrame({"mean_importance": perm.importances_mean, "std": perm.importances_std},
                          index=X_test.columns).sort_values("mean_importance", ascending=False)

# ---------------------------------------------------------------- fairness
# Group fairness on TEST at the chosen threshold, for the attributes the
# model takes as inputs. Descriptive only: nothing is selected on it. Rows
# with the attribute missing are left out of that attribute's groups.
def _r4(x):
    return None if x is None or x != x else round(float(x), 4)
_ft = X_test.assign(_y=y_test.to_numpy(), _p=(chosen_proba >= CHOSEN_THRESHOLD).astype(int))
fairness = {"threshold": CHOSEN_THRESHOLD, "split": "test", "attributes": {}}
for _attr in ["Gender", "Marital_Status", "Property_Area"]:
    _groups = {}
    for _lvl, _d in _ft.groupby(_attr):
        _groups[str(_lvl)] = {"n": int(len(_d)), "actual_rate": _r4(_d["_y"].mean()),
                              "predicted_rate": _r4(_d["_p"].mean()),
                              "tpr": _r4(_d.loc[_d["_y"] == 1, "_p"].mean()),
                              "fpr": _r4(_d.loc[_d["_y"] == 0, "_p"].mean())}
    _pr = [g["predicted_rate"] for g in _groups.values()]
    _tpr = [g["tpr"] for g in _groups.values()]
    fairness["attributes"][_attr] = {
        "groups": _groups,
        "disparate_impact_ratio": _r4(min(_pr) / max(_pr)),
        "tpr_gap": _r4(max(_tpr) - min(_tpr))}

# ---------------------------------------------------------------- save + metrics
final_model = best_model.best_estimator_
joblib.dump(final_model, BASE / "loan_model.joblib")
reloaded = joblib.load(BASE / "loan_model.joblib")
assert abs(accuracy_score(y_test, (reloaded.predict_proba(X_test)[:, 1] >= CHOSEN_THRESHOLD).astype(int))
           - chosen_test["accuracy"]) < 1e-9
MODEL_SHA256 = hashlib.sha256((BASE / "loan_model.joblib").read_bytes()).hexdigest()
corr = df[num_cols + ["Loan_Approved"]].corr()
target_corr = corr["Loan_Approved"].drop("Loan_Approved").sort_values()
in_rect = (df["Credit_Score"] >= 650) & (df["DTI_Ratio"] <= 0.40)

def _f(x):
    return round(float(x), 4) if isinstance(x, (float, np.floating)) else x

metrics = {
  "run_date": RUN_DATE,
  "versions": {"python": platform.python_version(),
               "numpy": np.__version__, "pandas": pd.__version__,
               "matplotlib": __import__("matplotlib").__version__,
               "seaborn": __import__("seaborn").__version__,
               "scikit-learn": __import__("sklearn").__version__,
               "scipy": __import__("scipy").__version__, "joblib": joblib.__version__},
  "data_sha256": DATA_SHA256, "model_sha256": MODEL_SHA256, "random_state": RANDOM_STATE,
  "data": {"rows_raw": int(len(df_raw)), "rows_labelled": int(len(df)),
           "approved": int((df["Loan_Approved"] == 1).sum()),
           "rejected": int((df["Loan_Approved"] == 0).sum()),
           "train_n": int(len(X_train)), "test_n": int(len(X_test)),
           "train_approval_rate": _f(y_train.mean()), "test_approval_rate": _f(y_test.mean())},
  "correlations_with_target": {k: _f(v) for k, v in target_corr.items()},
  "baseline_cv": {n: {k: {"mean": _f(v[0]), "std": _f(v[1])} for k, v in d.items()}
                  for n, d in baseline_cv.items()},
  "baseline_test_at_0.5": {n: {k: _f(v) if isinstance(v, float) else v for k, v in r.items()}
                           for n, r in base_test.items()},
  "tuned": {n: {"best_cv_f1": _f(gs.best_score_),
                "best_params": {k: (str(v) if v is None else v) for k, v in gs.best_params_.items()}}
            for n, gs in tuned.items()},
  "tuned_test_at_0.5": {n: {k: _f(v) if isinstance(v, float) else v for k, v in r.items()}
                        for n, r in tuned_test.items()},
  "feature_engineering": {
    "paired_f1_diff_fe_minus_no_fe": {n: {"mean": _f(v[0]), "std": _f(v[1])} for n, v in fe_paired.items()},
    "fe_cv_f1": {n: {"mean": _f(v[0]), "std": _f(v[1])} for n, v in fe_cv.items()},
    "tuned_gb_with_fe_best_cv_f1": _f(gs_fe.best_score_),
    "tuned_gb_with_fe_best_params": {k: (str(v) if v is None else v) for k, v in gs_fe.best_params_.items()},
    "tuned_gb_no_fe_best_cv_f1": _f(tuned["Gradient Boosting"].best_score_),
    "fe_kept": bool(fe_wins),
    "complete_case_gb_cv_f1_mean": _f(raw_cc["test_f1"].mean()),
    "complete_case_gb_cv_f1_std": _f(raw_cc["test_f1"].std()),
    "complete_case_train_n": int(cc_mask.sum())},
  "selected_model": best_cv_name,
  "selected_model_best_cv_f1": _f(best_model.best_score_),
  "selected_model_best_params": {k: (str(v) if v is None else v) for k, v in best_model.best_params_.items()},
  "threshold": {"rule": "minimise 5*FP + 1*FN on out-of-fold predictions on TRAIN (5-fold cross_val_predict); probabilities uncalibrated",
                "chosen_threshold": CHOSEN_THRESHOLD,
                "oof_table": [{k: _f(v) if isinstance(v, float) else v for k, v in r.items()} for r in oof_rows],
                "f1_max_oof_threshold": float(f1_max_row["threshold"])},
  "test_chosen_model": {k: _f(v) if isinstance(v, float) else v for k, v in chosen_test.items()},
  "test_chosen_model_at_0.5": {k: _f(v) if isinstance(v, float) else v for k, v in chosen_test_05.items()},
  "test_confusion_matrix": {"tn": chosen_test["tn"], "fp": chosen_test["fp"],
                            "fn": chosen_test["fn"], "tp": chosen_test["tp"]},
  "test_bootstrap_ci_95": boot_ci, "test_wilson_ci_95": wilson_ci,
  "decision_boundary_650_040": {"in_rectangle_n": int(in_rect.sum()),
    "approval_rate_inside": _f(df.loc[in_rect, "Loan_Approved"].mean()),
    "approval_rate_outside": _f(df.loc[~in_rect, "Loan_Approved"].mean()),
    "share_of_approvals_inside": _f((df.loc[in_rect, "Loan_Approved"] == 1).sum() / df["Loan_Approved"].sum())},
  "feature_importance": {k: {"importance": _f(v["importance"]), "share_pct": _f(v["share_pct"])}
                         for k, v in imp_table.to_dict("index").items()},
  "permutation_importance_test_f1_top12": {k: {"mean": _f(v["mean_importance"]), "std": _f(v["std"])}
                                           for k, v in perm_table.head(12).to_dict("index").items()},
  "curves": _curves,
  "bands": _bands,
  "outcome_distributions": _outcome,
  "missingness": _missing,
  "fairness": fairness,
}
(BASE / "metrics.json").write_text(json.dumps(metrics, indent=2))
print("wrote", BASE / "loan_model.joblib", "and", BASE / "metrics.json")
print("selected:", best_cv_name, "test F1:", chosen_test["f1"], "ROC-AUC:", chosen_test["roc_auc"])
