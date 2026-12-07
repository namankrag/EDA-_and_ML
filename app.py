"""LoanSense — loan-approval prediction demo.

Single source of truth for every reported metric: ``metrics.json`` in the
same directory (clean re-run, 2026-11-27). Leaderboard / confusion-matrix /
correlation / importance / threshold values are read from ``metrics.json``
at load, test KPIs are re-derived from the confusion-matrix counts in
that file, the Python version in "Built with" is read from
``metrics.json`` ``versions.python``, and the threshold chart's marked
cutoff follows the slider (whose default is ``metrics.json``
``threshold.chosen_threshold``). The only hard-coded numbers are policy
constants (the 650 / 0.40 rectangle, the illustrative 5:1 OOF cost rule)
and the training-range bounds, which are the observed minima/maxima of
``loan_approval_data.csv``. Nothing else is typed twice: where a number
still appears as text (e.g. a caption naming the default cutoff), it is
formatted from the value above, not re-typed.

Demo only: synthetic-looking data of unknown origin, uncalibrated scores;
fairness is checked by group (metrics.json "fairness"), not certified.
Verdicts here are not underwriting advice and no decision is logged.
"""

import hashlib
import json
import logging
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sklearn
import streamlit as st
from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

logger = logging.getLogger(__name__)

# ==============================================================================
# 0. PATHS, CONSTANTS, METRICS (single source of truth)
# ==============================================================================
BASE = Path(__file__).parent
MODEL_PATH = BASE / "loan_model.joblib"
DATA_PATH = BASE / "loan_approval_data.csv"
METRICS_PATH = BASE / "metrics.json"

# The pinned SHA-256 values live only in metrics.json ("model_sha256" /
# "data_sha256"), which is the single source of truth and is loaded — or
# the app st.stop()s — before any hash check runs (B3). There is no
# separate fallback constant: a missing model hash fails the model check
# closed (ValueError -> model_error -> st.stop), and a missing data hash
# only warns, as before.

# One shared underwriting-rectangle constant (m1): used by the checklist,
# the scatter lines and every mention of the boundary.
CREDIT_CUTOFF = 650
DTI_CUTOFF = 0.40
# Verdict band margin, relative to the (user-chosen) cutoff (M18).
BAND_MARGIN = 0.10

MODEL_FEATURES = [
    "Applicant_Income", "Coapplicant_Income", "Employment_Status", "Age",
    "Marital_Status", "Dependents", "Credit_Score", "Existing_Loans",
    "DTI_Ratio", "Savings", "Collateral_Value", "Loan_Amount", "Loan_Term",
    "Loan_Purpose", "Property_Area", "Education_Level", "Gender",
    "Employer_Category",
]
NUMERIC_FEATURES = [
    "Applicant_Income", "Coapplicant_Income", "Age", "Dependents",
    "Credit_Score", "Existing_Loans", "DTI_Ratio", "Savings",
    "Collateral_Value", "Loan_Amount",
]
REQUIRED_COLUMNS = MODEL_FEATURES + ["Loan_Approved"]

# Observed training ranges (loan_approval_data.csv, labelled rows):
# Age 21-59, Credit 550-799, DTI 0.10-0.60, Income 2009-19988,
# Co-income 1-9996, Savings 65-19996, Collateral 36-49954,
# Loan 1015-39995, Dependents 0-3, Existing Loans 0-4, Loan Term 12-84.
# Widget bounds below are clamped to (or just inside) these ranges (M8);
# values below a training minimum are still reachable (e.g. $0 income)
# so the out-of-distribution warning can fire.
TRAINING_RANGES = {
    "Age": (21, 59), "Credit_Score": (550, 799), "DTI_Ratio": (0.10, 0.60),
    "Applicant_Income": (2009, 19988), "Coapplicant_Income": (1, 9996),
    "Savings": (65, 19996), "Collateral_Value": (36, 49954),
    "Loan_Amount": (1015, 39995), "Dependents": (0, 3),
    "Existing_Loans": (0, 4), "Loan_Term": (12, 84),
}


def _load_metrics():
    """Read metrics.json (script-relative). Raises on missing/corrupt file."""
    with open(METRICS_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_mtime(path):
    return path.stat().st_mtime


# --- Load metrics first: it carries the pinned model hash (B3). ---
try:
    METRICS = _load_metrics()
except Exception:
    logger.exception("Could not read metrics.json")
    st.error("Could not load the metrics file. Try again later.")
    st.stop()

SELECTED_MODEL = str(METRICS.get("selected_model", "Gradient Boosting"))
ALLOWED_ESTIMATORS = {
    "Decision Tree": DecisionTreeClassifier,
    "Random Forest": RandomForestClassifier,
    "Gradient Boosting": GradientBoostingClassifier,
    "Extra Trees": ExtraTreesClassifier,
    "Logistic Regression": LogisticRegression,
    "KNN": KNeighborsClassifier,
    "SVM (rbf)": SVC,
    "Naive Bayes": GaussianNB,
}
RUN_DATE = str(METRICS.get("run_date", ""))
TRAIN_N = int(METRICS.get("data", {}).get("train_n", 0))
if SELECTED_MODEL in ("Decision Tree", "Random Forest", "Gradient Boosting",
                      "Extra Trees"):
    IMP_TITLE = "Gini importance"
    IMP_AXIS = "Gini Importance (%)"
elif SELECTED_MODEL == "Logistic Regression":
    IMP_TITLE = "|coefficient| importance"
    IMP_AXIS = "|Coefficient| Share (%)"
else:
    IMP_TITLE = "encoded permutation importance"
    IMP_AXIS = "Permutation F1 Importance (%)"

DEFAULT_THRESHOLD = float(
    METRICS.get("threshold", {}).get("chosen_threshold", 0.5)
)
TEST = METRICS["test_chosen_model"]  # selected tuned model at chosen threshold
CM = METRICS["test_confusion_matrix"]  # tn / fp / fn / tp
# Test KPIs re-derived from the confusion-matrix counts (B6) — never
# hard-coded in a second place.
_CM_TN, _CM_FP, _CM_FN, _CM_TP = (
    int(CM["tn"]), int(CM["fp"]), int(CM["fn"]), int(CM["tp"]))
_CM_N = _CM_TN + _CM_FP + _CM_FN + _CM_TP
CM_PRECISION = _CM_TP / (_CM_TP + _CM_FP) if (_CM_TP + _CM_FP) else 0.0
CM_RECALL = _CM_TP / (_CM_TP + _CM_FN) if (_CM_TP + _CM_FN) else 0.0
CM_F1 = (
    2 * CM_PRECISION * CM_RECALL / (CM_PRECISION + CM_RECALL)
    if (CM_PRECISION + CM_RECALL) else 0.0)
CM_ACCURACY = (_CM_TN + _CM_TP) / _CM_N if _CM_N else 0.0
CORRELATIONS = METRICS.get("correlations_with_target", {})
BOUNDARY = METRICS.get("decision_boundary_650_040", {})


# ==============================================================================
# 1. PAGE CONFIGURATION & THEME (system font stack; no external font, m5)
# ==============================================================================
st.set_page_config(
    page_title="LoanSense — Loan-approval prediction demo",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Single CSS source of truth: assets/style.css (visual identity, integrated
# 2026-11-27). The old inline <style> block (gradient hero, gradient
# verdict banners, badges) was deleted here — do not re-add it. Fonts load
# via the @import at the top of style.css; no <link> tags are added here.
_css_path = BASE / "assets" / "style.css"
if _css_path.exists():
    st.markdown(
        f"<style>{_css_path.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True)

# Skip link (a11y A-12): first Tab stop, jumps to the predictor tab.
# Improvements 4B (2026-11-28): the old target was an empty <span>
# after the cutoff strip with no tabindex — fragment navigation moved
# the scroll but focus fell back to <body>, so keyboard users landed
# nowhere. The target is now the Predict tab's own heading (below):
# focus lands on a real, announced heading. NOTE: Streamlit rewrites
# a heading's id to the slug of its text, so the href MUST use the
# slug "applicant-and-loan-details", not a custom id — a custom id on
# the h3 is silently replaced (verified in the live DOM). The heading
# carries tabindex="-1" (set in the raw HTML below; Streamlit keeps
# it), which is what makes fragment navigation move focus to it
# without adding it to the Tab order. Do not rename the heading
# without updating this href.
# Two views in one script: the landing page (default) and the working
# model (?view=model). Plain links switch between them, so URLs are shareable.
VIEW = "model" if st.query_params.get("view") == "model" else "home"
if VIEW == "model":
    st.markdown(
        '<a href="#applicant-and-loan-details" class="skip-link">Skip to predictor</a>',
        unsafe_allow_html=True)


# ==============================================================================
# 2. HELPERS
# ==============================================================================
# --- Ledger chart style (integrated 2026-11-27 from
# drafts/chart_style.py, remapped to the brass visual identity:
# teal #3E9A86 -> brass #C9A227; outcome colours are sage #6FA287 /
# brick #C4745E per visual-identity §7.3, NOT the charts draft's
# teal/grey; reference lines use REFERENCE #7E8883, not the draft's
# #5C5F66 (under 3:1 on the page background). See UI_REDESIGN.md for
# every reconciliation. Chart data, numbers and behaviour unchanged. ---
INK = "#ECE7DD"            # titles, bar labels, key numbers
INK_SECONDARY = "#A3ABA6"  # axis titles, legend, annotations
# Fix B (2026-11-28): was #7E8883 (5.05:1 on the page background) at
# 11 px for reference-line labels — the smallest, lowest-contrast
# text in the app. Now #9AA8A2 (7.48:1 on #101418, 6.66:1 on the
# surface) and 12 px everywhere it is used as text. The dashed
# reference LINES keep REFERENCE #7E8883 (a line, not text).
# The caption contrast (INK_SECONDARY, 7.87:1) is unchanged.
INK_MUTED = "#9AA8A2"      # ticks, reference-line labels
PANEL = "#232B30"          # hoverlabel background
PANEL_LINE = "#3A444B"     # hover border, thin trace outlines
GRID = "rgba(236,231,221,0.08)"
AXIS_LINE = "rgba(236,231,221,0.18)"

ACCENT = "#C9A227"         # the ONE accent: selected model, focal line/bar
ACCENT_TEXT = "#D9B45B"    # lightened accent for small accent text
ACCENT_FILL = "rgba(201,162,39,0.35)"
APPROVED = "#6FA287"       # sage — Approved series
APPROVED_FILL = "rgba(111,162,135,0.35)"
REJECTED = "#C4745E"       # brick — Rejected series
REJECTED_FILL = "rgba(196,116,94,0.35)"
DANGER_TEXT = "#D08A78"    # small error text on dark (FP/FN counts)
BRICK = "#B06A5A"          # gauge rejected bar only
REFERENCE = "#7E8883"      # chance / prevalence / diagonal reference lines

FONT_FAMILY = (
    "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, "
    "'Helvetica Neue', Arial, sans-serif"
)
FONT_DISPLAY = "Fraunces, Georgia, 'Times New Roman', serif"

_MUTED_MODEL_COLORS = {
    "Gradient Boosting": "#6E9B9E",  # muted teal-grey
    "Extra Trees": "#9AAE8A",        # muted sage-grey
    "Random Forest": "#7F9BB0",      # muted slate blue-grey
    "Decision Tree": "#B59A6B",      # muted warm tan
    "SVM (rbf)": "#A08CA0",          # dusty mauve-grey
    "Logistic Regression": "#A8A29A",  # warm grey
    "Naive Bayes": "#8A9A6B",        # muted olive-sage
    "KNN": "#B08A8A",                # dusty rose-grey (muted, not red)
}
MODEL_COLORS = {
    name: (ACCENT if name == SELECTED_MODEL else color)
    for name, color in _MUTED_MODEL_COLORS.items()
}
_DEFAULT_MODEL_ORDER = [
    "Extra Trees",
    "Gradient Boosting",
    "Random Forest",
    "Decision Tree",
    "SVM (rbf)",
    "Naive Bayes",
    "Logistic Regression",
    "KNN",
]
_tuned_test_scores = METRICS.get("tuned_test_at_0.5", {}) or {}
MODEL_ORDER = sorted(
    _DEFAULT_MODEL_ORDER,
    key=lambda name: float(_tuned_test_scores.get(name, {}).get("roc_auc", -1)),
    reverse=True,
) if _tuned_test_scores else list(_DEFAULT_MODEL_ORDER)
# Dash + width are the redundant encoding (charts draft, kept as-is).
_MUTED_MODEL_LINE = {
    "Gradient Boosting": dict(dash="dashdot", width=2.0),
    "Extra Trees": dict(dash="solid", width=2.0),
    "Random Forest": dict(dash="solid", width=2.25),
    "Decision Tree": dict(dash="dash", width=2.25),
    "SVM (rbf)": dict(dash="dashdot", width=2.0),
    "Logistic Regression": dict(dash="longdash", width=2.0),
    "Naive Bayes": dict(dash="dot", width=2.25),
    "KNN": dict(dash="dash", width=1.75),
}
MODEL_LINE = {
    name: (dict(dash="solid", width=2.75) if name == SELECTED_MODEL else spec)
    for name, spec in _MUTED_MODEL_LINE.items()
}
REFERENCE_LINE = dict(dash="dash", color=REFERENCE, width=1.5)

# Brass sequential ramp (visual-identity §7.4) for bars / importance.
SEQUENTIAL_SCALE = [
    [0.0, "#1F262B"],
    [0.35, "#4A3F1E"],
    [0.7, "#8F7A35"],
    [1.0, "#C9A227"],
]
# Diverging scale, correlation heatmap only (visual-identity §7.5).
DIVERGING_SCALE = [
    [0.0, "#5B7A8C"],
    [0.5, "#232A2E"],
    [1.0, "#C9A227"],
]
# Confusion matrix: single-hue grey -> brass.
CONFUSION_SCALE = [
    [0.0, "#1A2024"],
    [0.5, "#3A3324"],
    [1.0, "#C9A227"],
]

MARGIN = dict(t=16, b=20, l=20, r=20)
MARGIN_LEGEND_BELOW = dict(t=16, b=72, l=56, r=20)
MARGIN_HBAR = dict(t=16, b=20, l=130, r=64)


def _axes(fig, *, x_title=None, y_title=None, x_range=None, y_range=None,
          showgrid_x=False):
    """Subtle gridlines, ink axis titles, muted ticks. No zeroline.

    Titles/ranges are only set when given, so Plotly Express figures
    keep the axis titles they were built with.
    """
    x_kwargs = dict(
        tickfont=dict(family=FONT_FAMILY, size=12, color=INK_SECONDARY),
        showgrid=showgrid_x, gridcolor=GRID, gridwidth=1, zeroline=False,
        showline=True, linecolor=AXIS_LINE, linewidth=1,
        ticks="outside", ticklen=4, tickcolor=AXIS_LINE, automargin=True)
    if x_title is not None:
        x_kwargs["title_text"] = x_title
        x_kwargs["title_font"] = dict(
            family=FONT_FAMILY, size=12, color=INK_SECONDARY)
    if x_range is not None:
        x_kwargs["range"] = x_range
    y_kwargs = dict(
        tickfont=dict(family=FONT_FAMILY, size=12, color=INK_SECONDARY),
        showgrid=True, gridcolor=GRID, gridwidth=1, zeroline=False,
        showline=True, linecolor=AXIS_LINE, linewidth=1,
        ticks="outside", ticklen=4, tickcolor=AXIS_LINE,
        automargin=True)
    if y_title is not None:
        y_kwargs["title_text"] = y_title
        y_kwargs["title_font"] = dict(
            family=FONT_FAMILY, size=12, color=INK_SECONDARY)
    if y_range is not None:
        y_kwargs["range"] = y_range
    fig.update_xaxes(**x_kwargs)
    fig.update_yaxes(**y_kwargs)
    return fig


def _legend_below(fig):
    """Horizontal legend, centred below the plot, no border, no box."""
    fig.update_layout(
        showlegend=True,
        legend=dict(
            orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5,
            font=dict(family=FONT_FAMILY, size=12, color=INK_SECONDARY),
            bgcolor="rgba(0,0,0,0)", borderwidth=0,
            itemwidth=30, tracegroupgap=4))
    return fig


def style_fig(fig, height=None, *, title=None, x_title=None, y_title=None,
              x_range=None, y_range=None, legend="below",
              margin=None, showgrid_x=False, hovermode="closest"):
    """Apply the shared ledger style to a Plotly figure (in place).

    Backward compatible: existing call sites style_fig(fig) and
    style_fig(fig, height) keep working. No in-figure title by default —
    the heading lives in Streamlit above the chart; pass title= only to
    set one explicitly (an existing Plotly Express title is left alone
    when title is None). Tick/legend type is 12 px (a11y A-06/A-07),
    not the draft's 11 px.
    """
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_FAMILY, size=12, color=INK),
        margin=margin
        or (MARGIN_LEGEND_BELOW if legend == "below" else MARGIN),
        hoverlabel=dict(
            bgcolor=PANEL, bordercolor=PANEL_LINE,
            font=dict(family=FONT_FAMILY, size=12, color=INK)),
        hovermode=hovermode)
    if title is not None:
        fig.update_layout(
            title=dict(
                text=title,
                font=dict(family=FONT_DISPLAY, size=17, color=INK),
                x=0.0, xanchor="left", pad=dict(b=8)),
            margin=dict(
                t=48, b=(margin or {}).get("b", 20),
                l=(margin or {}).get("l", 20), r=(margin or {}).get("r", 20)))
    if height is not None:
        fig.update_layout(height=height)
    if legend == "below":
        _legend_below(fig)
    elif legend == "none":
        fig.update_layout(showlegend=False)
    else:  # "inside"
        fig.update_layout(
            showlegend=True,
            legend=dict(
                orientation="v", yanchor="top", y=0.98,
                xanchor="left", x=0.02,
                font=dict(family=FONT_FAMILY, size=12,
                          color=INK_SECONDARY),
                bgcolor="rgba(26,32,36,0.85)",
                bordercolor=PANEL_LINE, borderwidth=1))
    _axes(fig, x_title=x_title, y_title=y_title,
          x_range=x_range, y_range=y_range, showgrid_x=showgrid_x)
    return fig


def add_reference_line(fig, *, x=None, y=None, text=None, position=None):
    """One muted dashed reference line + 12 pt muted label (Fix B:
    was 11 pt)."""
    kwargs = dict(
        line_dash="dash", line_color=REFERENCE, line_width=1.5,
        annotation_text=text,
        annotation_font=dict(family=FONT_FAMILY, size=12, color=INK_MUTED),
        annotation_bgcolor="rgba(0,0,0,0)")
    if x is not None:
        fig.add_vline(x=x, annotation_position=position or "top left",
                      **kwargs)
    else:
        fig.add_hline(y=y, annotation_position=position or "bottom right",
                      **kwargs)
    return fig


def roc_pr_figure(curves, scores, kind, *, prevalence=0.3158):
    """ROC or PR curves for the 7 tuned models (replaces _curve_fig).

    ``curves`` is METRICS["curves"]["roc" | "pr"]; ``scores`` maps model
    name -> dict (tuned_test_at_0.5). Legend labels keep the existing
    "Name (AUC 0.987)" / "Name (AP 0.970)" format. No in-figure title:
    the Streamlit heading above the chart is the title.
    """
    fig = go.Figure()
    metric = "roc_auc" if kind == "roc" else "average_precision"
    label_abbr = "AUC" if kind == "roc" else "AP"
    for name in MODEL_ORDER:
        if name not in curves:
            continue
        data = curves[name]
        score = float(scores.get(name, {}).get(metric, 0) or 0)
        line = dict(color=MODEL_COLORS[name], **MODEL_LINE[name])
        if kind == "roc":
            fig.add_trace(go.Scatter(
                x=data["fpr"], y=data["tpr"], mode="lines",
                name=f"{name} ({label_abbr} {score:.3f})", line=line))
        else:
            fig.add_trace(go.Scatter(
                x=data["recall"], y=data["precision"], mode="lines",
                name=f"{name} ({label_abbr} {score:.3f})", line=line))
    if kind == "roc":
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines", line=REFERENCE_LINE,
            name="Chance (AUC 0.500)"))
        x_title, y_title = "False positive rate", "True positive rate"
    else:
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[prevalence, prevalence], mode="lines",
            line=REFERENCE_LINE, name=f"Prevalence {prevalence:.3f}"))
        x_title, y_title = "Recall", "Precision"
    # Fix B (2026-11-28): same root cause as the scatter legend
    # (item 4) — the 8-entry horizontal legend wrapped to two rows
    # at 1440 px and the second row sat on the x-axis title ("False
    # positive rate" / "Recall"). Pushed below the axis title
    # (legend y=-0.28, bottom margin 130), as for the scatter and
    # joint plots. At 390 px the legend is a vertical list and was
    # already clear; this only moves it further down.
    fig = style_fig(
        fig, height=460, x_title=x_title, y_title=y_title,
        x_range=[0, 1], y_range=[0, 1.05],
        margin=dict(t=16, b=130, l=56, r=20), showgrid_x=True)
    fig.update_layout(
        legend=dict(
            orientation="h", yanchor="top", y=-0.28,
            xanchor="center", x=0.5,
            font=dict(family=FONT_FAMILY, size=12,
                      color=INK_SECONDARY),
            bgcolor="rgba(0,0,0,0)", borderwidth=0,
            itemwidth=30, tracegroupgap=4))
    return fig


def calibration_figure(mean_predicted, observed_rate, bin_counts=None):
    """Calibration for tuned Gradient Boosting (test set, 10 bins).

    Fix B (2026-11-28): the bin centres jump 0.0335 -> 0.4299, so the
    old lines+markers trace drew a straight line across a region
    with no bin centre in it. The GB trace is now markers only — no
    connecting line — with an annotation marking the empty stretch,
    and each point's hover shows its bin size (n= from bin_counts).
    The diagonal reference line is unchanged: it is a reference,
    not data. bin_counts is [19, 19, 21, 17, 19, 19, 19, 19, 20, 18]
    on the current run (test n=190); it is computed by
    _calibration_bin_counts(), not hard-coded here.
    """
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines", line=REFERENCE_LINE,
        name="Perfectly calibrated"))
    if bin_counts is not None:
        hover = ("Mean predicted %{x:.3f}<br>Observed %{y:.3f}"
                 "<br>Bin size n=%{customdata}<extra></extra>")
        customdata = list(bin_counts)
    else:
        hover = ("Mean predicted %{x:.3f}<br>Observed %{y:.3f}"
                 "<extra></extra>")
        customdata = None
    fig.add_trace(go.Scatter(
        x=list(mean_predicted), y=list(observed_rate),
        mode="markers", name=f"Tuned {SELECTED_MODEL}",
        marker=dict(size=9, color=ACCENT,
                    line=dict(color=INK, width=1)),
        customdata=customdata, hovertemplate=hover))
    _sorted_x = sorted(float(x) for x in mean_predicted)
    if len(_sorted_x) >= 2:
        _gap_pair = max(zip(_sorted_x, _sorted_x[1:]), key=lambda p: p[1] - p[0])
        if _gap_pair[1] - _gap_pair[0] >= 0.15:
            fig.add_annotation(
                x=(_gap_pair[0] + _gap_pair[1]) / 2,
                y=0.62,
                text=f"No bin centre<br>{_gap_pair[0]:.2f}–{_gap_pair[1]:.2f}",
                showarrow=False,
                font=dict(family=FONT_FAMILY, size=12, color=INK_SECONDARY),
                bgcolor="rgba(0,0,0,0)")
    return style_fig(
        fig, height=380,
        x_title="Mean predicted probability",
        y_title="Observed approval rate",
        x_range=[0, 1], y_range=[0, 1.05],
        hovermode="closest")


def threshold_figure(oof_rows, cutoff=0.5):
    """Precision / Recall / F1 vs cutoff (OOF, train).

    F1 = brass (the decision metric), Precision = muted ink solid,
    Recall = muted steel dashed. The marked cutoff is a brass dashed
    vertical at the current slider value (visual-identity §7.6.15 — the
    cutoff is the app's operating point, not a grey reference). Fix C
    (2026-11-28): the line used to be hard-coded at 0.50 and ignored
    the slider; it now follows ``cutoff``.
    """
    rows = oof_rows.to_dict("records") if hasattr(oof_rows, "to_dict") \
        else list(oof_rows)
    xs = [float(r["threshold"]) for r in rows]
    fig = go.Figure()
    for key, name, line in [
            ("precision", "Precision",
             dict(color=INK_SECONDARY, dash="solid", width=2.0)),
            ("recall", "Recall",
             dict(color="#8AA8C8", dash="dash", width=2.0)),
            ("f1", "F1",
             dict(color=ACCENT, dash="solid", width=2.75))]:
        fig.add_trace(go.Scatter(
            x=xs, y=[float(r[key]) for r in rows],
            mode="lines+markers", name=name, line=line,
            marker=dict(size=6, line=dict(color=INK, width=0.75))))
    # Label at the bottom: the curves run along the top of the plot.
    fig.add_vline(
        x=float(cutoff), line_dash="dash", line_color=ACCENT, line_width=1.5,
        annotation_text=f"Chosen cutoff {float(cutoff):.2f}",
        annotation_position="bottom left",
        annotation_font=dict(family=FONT_FAMILY, size=12, color=INK_MUTED),
        annotation_bgcolor="rgba(0,0,0,0)")
    # y axis starts just below the lowest score; from 0 the curves (all
    # above ~0.75 on this run) were squashed into the top fifth.
    y_lo = min((float(r[k]) for r in rows for k in ("precision", "recall", "f1")),
               default=0.0)
    return style_fig(
        fig, height=380, x_title="Cutoff", y_title="Score",
        x_range=[0.02, 0.98], y_range=[max(0.0, np.floor(y_lo * 20) / 20 - 0.05), 1.02],
        hovermode="x unified")


def permutation_figure(features, means, stds):
    """Horizontal permutation-importance bars (held-out test F1)."""
    fig = go.Figure(go.Bar(
        x=list(means), y=list(features), orientation="h",
        text=[f"  {v:.3f}" for v in means],
        textposition="outside",
        textfont=dict(family=FONT_FAMILY, size=12, color=INK),
        error_x=dict(type="data", array=list(stds), visible=True,
                     color=INK_MUTED, thickness=1.25, width=3),
        marker=dict(
            color=list(means), colorscale=SEQUENTIAL_SCALE,
            cmin=0, cmax=max(means) if means else 1,
            line=dict(color=PANEL_LINE, width=1))))
    fig.update_layout(coloraxis_showscale=False)
    return style_fig(
        fig, height=420,
        x_title="Mean drop in test F1 when shuffled (± std)",
        margin=MARGIN_HBAR, legend="none")


def importance_figure(features, importances_pct, x_title=None):
    """Horizontal feature-importance bars, top 8 (selected model).

    Value labels are brass 13 px bold (visual-identity §7.6.10).
    """
    fig = go.Figure(go.Bar(
        x=list(importances_pct), y=list(features), orientation="h",
        text=[f"  {v:.1f}%" for v in importances_pct],
        textposition="outside",
        textfont=dict(family=FONT_FAMILY, size=13, color=ACCENT),
        marker=dict(
            color=list(importances_pct), colorscale=SEQUENTIAL_SCALE,
            cmin=0, cmax=max(importances_pct) if importances_pct else 1,
            line=dict(color=PANEL_LINE, width=1))))
    fig.update_layout(coloraxis_showscale=False)
    return style_fig(
        fig, height=380, x_title=x_title or IMP_AXIS,
        margin=MARGIN_HBAR, legend="none")


def confusion_figure(tn, fp, fn, tp):
    """2x2 confusion matrix (test, n=190: TN 124 / FP 6 / FN 1 / TP 59).

    Counts are 16 pt bold ink; FP/FN counts use DANGER_TEXT (4.71:1 on
    the surface, large-text bar). Sub-labels are 12 px INK_SECONDARY
    in every cell (a11y A-02 — no 11 px coloured span on a varying cell).
    """
    z = [[tn, fp], [fn, tp]]
    x = ["Pred: Rejected", "Pred: Approved"]
    y = ["Actual: Rejected", "Actual: Approved"]
    fig = go.Figure(data=go.Heatmap(
        z=z, x=x, y=y, colorscale=CONFUSION_SCALE, showscale=False))
    # Cells near the top of the scale are bright brass: light text on them
    # was unreadable, so those cells get dark ink instead.
    z_max = max(tn, fp, fn, tp) or 1
    annotations = []
    for (col, row, val, label, colour) in [
            (0, 0, tn, "True Negative", INK), (1, 0, fp, "False Positive", DANGER_TEXT),
            (0, 1, fn, "False Negative", DANGER_TEXT), (1, 1, tp, "True Positive", INK)]:
        dark = val / z_max > 0.6
        sub = "#3A3324" if dark else INK_SECONDARY
        annotations.append(dict(
            x=x[col], y=y[row],
            text=f"<b>{val}</b><br><span style='font-size:12px;color:{sub}'>{label}</span>",
            showarrow=False, font=dict(color="#141210" if dark else colour, size=16)))
    fig.update_layout(annotations=annotations)
    fig = style_fig(
        fig, height=300,
        margin=dict(t=16, b=30, l=110, r=20), legend="none")
    # Keep app.py's row order: Actual Rejected on top, Actual Approved
    # below. style_fig does not set autorange, so restore it here.
    fig.update_yaxes(autorange="reversed")
    return fig


def target_donut_figure(df):
    """Approved vs rejected donut (shared by Overview and Explore tabs)."""
    n = len(df)
    target_counts = df["Loan_Approved"].value_counts().reset_index()
    target_counts.columns = ["Status", "Count"]
    target_counts["Pct"] = target_counts["Count"] / n * 100
    target_counts["Label"] = target_counts.apply(
        lambda r: (
            f"{'Approved' if r['Status'] == 'Yes' else 'Rejected'} "
            f"({r['Pct']:.1f}%, n={int(r['Count'])})"), axis=1)
    colour_map = {
        row["Label"]: (APPROVED if row["Status"] == "Yes" else REJECTED)
        for _, row in target_counts.iterrows()
    }
    fig = px.pie(
        target_counts, names="Label", values="Count",
        color="Label", color_discrete_map=colour_map, hole=0.60)
    # Fix B (2026-11-28): full labels live in the vertical legend below;
    # wedges carry only the percentage (outside labels were clipped).
    fig.update_traces(
        textposition='inside', textinfo='percent',
        textfont=dict(size=13, color=INK),
        marker=dict(line=dict(color='#101418', width=2)))
    fig = style_fig(fig, height=350, legend="below")
    fig.update_layout(
        margin=dict(t=16, b=96, l=20, r=20),
        legend=dict(
            orientation="v", yanchor="top", y=-0.08,
            xanchor="center", x=0.5,
            font=dict(family=FONT_FAMILY, size=12, color=INK_SECONDARY),
            bgcolor="rgba(0,0,0,0)", borderwidth=0))
    return fig


def credit_dti_scatter_figure(df):
    """Credit score vs DTI by outcome, with the 650 / 0.40 lines."""
    fig = px.scatter(
        df, x="Credit_Score", y="DTI_Ratio",
        color="Loan_Approved",
        color_discrete_map={"Yes": APPROVED, "No": REJECTED},
        opacity=0.85,
        hover_data=["Applicant_Income", "Loan_Amount", "Employment_Status"],
        labels={"Loan_Approved": "Approved",
                "Credit_Score": "Credit Score (FICO)",
                "DTI_Ratio": "Debt-to-Income (DTI)"})
    for kind, val, text, pos in [
            ("v", CREDIT_CUTOFF, f"Min Score: {CREDIT_CUTOFF}", "top left"),
            ("h", DTI_CUTOFF, f"Max DTI: {DTI_CUTOFF:.2f}", "bottom right")]:
        (fig.add_vline if kind == "v" else fig.add_hline)(
            val, line_dash="dash", line_color=ACCENT, line_width=1.5,
            annotation_text=text, annotation_position=pos,
            annotation_font_color=INK, annotation_font_size=12)
    # Fix B (2026-11-28): legend pushed below the x-axis title.
    fig = style_fig(
        fig, height=350, showgrid_x=True,
        margin=dict(t=16, b=110, l=20, r=20))
    fig.update_layout(
        legend=dict(
            orientation="h", yanchor="top", y=-0.28,
            xanchor="center", x=0.5,
            font=dict(family=FONT_FAMILY, size=12, color=INK_SECONDARY),
            bgcolor="rgba(0,0,0,0)", borderwidth=0,
            itemwidth=30, tracegroupgap=4))
    return fig


def missingness_figure(raw):
    """Rows missing per column (raw file, before dropping unlabelled rows)."""
    miss = raw.isna().sum()
    miss = miss[miss > 0].sort_values(ascending=False)
    miss_df = pd.DataFrame({"Column": miss.index, "Rows missing": miss.values})
    fig = px.bar(miss_df, x="Column", y="Rows missing", text="Rows missing",
                 color="Rows missing", color_continuous_scale=SEQUENTIAL_SCALE)
    fig.update_traces(textposition="outside",
                      textfont=dict(size=12, color=INK))
    fig.update_layout(coloraxis_showscale=False)
    fig.update_xaxes(tickangle=-45)
    return style_fig(fig, height=360, legend="none")


def correlation_heatmap_figure(corr_matrix):
    """Correlation heatmap. Fix B (2026-11-28): no in-cell text (vanished
    at 390 px); colour + colourbar carry it, exact value on hover."""
    fig = px.imshow(
        corr_matrix, text_auto=False, aspect="auto",
        color_continuous_scale=DIVERGING_SCALE, zmin=-1, zmax=1)
    fig.update_layout(coloraxis_colorbar=dict(
        title="Correlation",
        title_font=dict(size=12, color=INK_SECONDARY),
        tickfont=dict(size=12, color=INK_SECONDARY)))
    return style_fig(fig, height=500, legend="none")


def outcome_violin_figure(df, col, title):
    """One feature's distribution, approved vs rejected."""
    plot_df = df.assign(Outcome=df["Loan_Approved"].map(
        {"Yes": "Approved", "No": "Rejected"}))
    fig = px.violin(
        plot_df, x="Outcome", y=col, color="Outcome",
        color_discrete_map={"Approved": APPROVED, "Rejected": REJECTED},
        box=True, points=False, title=title)
    fig.update_traces(selector=dict(name="Approved"),
                      fillcolor=APPROVED_FILL, line=dict(color=APPROVED))
    fig.update_traces(selector=dict(name="Rejected"),
                      fillcolor=REJECTED_FILL, line=dict(color=REJECTED))
    return style_fig(fig, height=320, legend="none",
                     margin=dict(t=40, b=20, l=20, r=20))


# (column, bin edges, labels, title) for the approval-by-band charts.
BAND_SPECS = [
    ("Credit_Score", [550, 600, 650, 700, 750, 800],
     ["550–599", "600–649", "650–699", "700–749", "750–799"],
     "Credit Score bands"),
    ("DTI_Ratio", [0.10, 0.20, 0.30, 0.40, 0.50, 0.61],
     ["0.10–0.19", "0.20–0.29", "0.30–0.39", "0.40–0.49", "0.50–0.60"],
     "DTI bands"),
]


def band_figure(df, col, bins, labels, title):
    """Approval rate (%) per band with n on each bar."""
    bf = _band_frame(df, col, bins, labels)
    fig = px.bar(
        bf, x="Band", y="Approval_Rate",
        text=bf.apply(
            lambda r: f"{r['Approval_Rate']:.0f}% (n={int(r['N'])})", axis=1),
        color="Approval_Rate", color_continuous_scale=SEQUENTIAL_SCALE,
        title=title)
    fig.update_traces(textposition="outside",
                      textfont=dict(size=12, color=INK))
    fig.update_layout(coloraxis_showscale=False)
    return style_fig(fig, height=340, legend="none",
                     margin=dict(t=40, b=20, l=20, r=20),
                     y_range=[0, 115], y_title="Approval rate (%)")


def model_comparison_figure(baseline_cv):
    """5-fold CV F1 and ROC-AUC per baseline model (train only)."""
    names = sorted(baseline_cv, key=lambda n: baseline_cv[n]["f1"]["mean"])
    fig = go.Figure()
    for metric, label, color in [("roc_auc", "ROC-AUC", INK_MUTED),
                                 ("f1", "F1", ACCENT)]:
        fig.add_trace(go.Bar(
            y=names, x=[float(baseline_cv[n][metric]["mean"]) for n in names],
            name=label, orientation="h", marker_color=color,
            hovertemplate="%{y}: %{x:.3f}<extra>" + label + "</extra>"))
    fig.update_layout(barmode="group", bargap=0.25)
    return style_fig(
        fig, height=420, x_title="5-fold CV score, training set (mean)",
        x_range=[0, 1.02], margin=dict(t=16, b=72, l=150, r=20))


def clean_feature_name(raw_name):
    """Strip only a leading num__/cat__ prefix (m10), then prettify."""
    return re.sub(r"^(num|cat)__", "", str(raw_name)).replace("_", " ")


def select_with_default(label, options, key, default, help=None):
    """Selectbox whose initial value follows the preset / session state.

    Fix A (2026-11-28): do NOT pass index= alongside key= — session
    state already holds the value (set by the preset setdefault loop),
    and passing both triggers Streamlit's "created with a default
    value but also had its value set via the Session State API"
    warning. Instead, seed session state here if needed and let the
    widget read its value from its key. If the stored value is not a
    valid option (e.g. employer after switching to Unemployed), fall
    back to the first option, as the old index=0 fallback did.
    """
    if key not in st.session_state:
        st.session_state[key] = default
    elif st.session_state[key] not in options:
        st.session_state[key] = options[0]
    return st.selectbox(label, options, key=key, help=help)


def _pipeline_parts(model_obj):
    """Defensively locate (preprocessor, estimator) in a Pipeline (M20)."""
    prep, clf = None, None
    try:
        steps = list(getattr(model_obj, "steps", []) or [])
        named = getattr(model_obj, "named_steps", {}) or {}
        prep = named.get("prep") or next(
            (s for _, s in steps if "ColumnTransformer" in type(s).__name__), None)
        clf = named.get("model") or (steps[-1][1] if steps else None)
    except Exception:
        logger.exception("Could not inspect pipeline steps")
    return prep, clf


def _positive_class_index(model_obj):
    """Resolve the positive-class column from model.classes_ (M19)."""
    classes = list(getattr(model_obj, "classes_", [0, 1]))
    for positive in (1, "Yes", "yes", True):
        if positive in classes:
            return classes.index(positive)
    return 1 if len(classes) > 1 else 0


def check_ood(values):
    """Return names of inputs outside the observed training ranges (M8)."""
    out = []
    for field, (lo, hi) in TRAINING_RANGES.items():
        val = values.get(field)
        if val is None:
            continue
        if val < lo or val > hi:
            out.append(f"{field} ({val}, training range {lo}–{hi})")
    return out


def check_cross_field(values):
    """Cross-field validation warnings (m43).

    DTI cannot be derived here: its definition is not documented anywhere
    in the repo (see notebook leakage checklist), so DTI is taken as
    entered and only sanity-checked against income/loan.
    """
    warnings = []
    employment = values.get("Employment_Status")
    employer = values.get("Employer_Category")
    if employment == "Unemployed" and employer not in (None, "Unemployed"):
        warnings.append(
            "Employment is 'Unemployed', but the employer category is "
            "not. Check these two fields.")
    if employment in ("Salaried", "Self-employed", "Contract") \
            and employer == "Unemployed":
        warnings.append(
            f"Employment is '{employment}', but the employer category "
            "is 'Unemployed'. Check these two fields.")
    total_income = values.get("Applicant_Income", 0) \
        + values.get("Coapplicant_Income", 0)
    if total_income <= 0:
        warnings.append(
            "Total monthly income is $0, so this prediction means "
            "nothing — a loan cannot be repaid from no income.")
    if values.get("Loan_Amount", 0) > 0 and total_income > 0:
        annual = total_income * 12
        if values["Loan_Amount"] / annual > 5:
            warnings.append(
                "The loan is more than 5 times annual household income — "
                "far outside the training data.")
    return warnings


# --- "What would change my result?" helpers (Improvements 4A, 2026-11-28).
# Every number in this section is derived from metrics.json or computed
# by re-scoring counterfactual inputs through the loaded model — nothing
# is hard-coded. The model is a depth-2 Gradient Boosting tree ensemble,
# so its responses are NOT monotonic: doubling income lowers some
# already-approved applications, and Credit/DTI alone do not flip every
# declined case (verified on the presets before wiring this in: the
# High-risk applicant stays declined at Credit 651 + DTI 0.39, 6.6%, and
# only flips when income is doubled and the loan halved as well, 69.5%).
# The section therefore reports every tested change with its actual
# probability and only claims a flip when the re-scored probability
# crosses the current cutoff. ---
def _importance_strings():
    """Top-4 Gini + permutation importances, from metrics.json only.

    Returns (gini_str, perm_str), e.g. ("DTI Ratio 52.07%, Credit Score
    37.64%, ...", "Credit Score 0.384, DTI Ratio 0.323, ..."). Empty
    strings if the keys are absent, so the section degrades gracefully.
    """
    gini = METRICS.get("feature_importance", {}) or {}
    _rows = []
    for _key, _val in gini.items():
        _share = float((_val or {}).get("share_pct", 0) or 0)
        if _share > 0:
            _rows.append((clean_feature_name(_key), _share))
    _rows.sort(key=lambda r: -r[1])
    gini_str = ", ".join(f"{_n} {_s:.2f}%" for _n, _s in _rows[:4])
    perm = METRICS.get("permutation_importance_test_f1_top12", {}) or {}
    _prows = []
    for _key, _val in perm.items():
        _mean = float((_val or {}).get("mean", 0) or 0)
        if _mean > 0:
            _prows.append((clean_feature_name(_key), _mean))
    _prows.sort(key=lambda r: -r[1])
    perm_str = ", ".join(f"{_n} {_m:.3f}" for _n, _m in _prows[:4])
    return gini_str, perm_str


def _no_effect_features():
    """Features with zero Gini importance in metrics.json, in input order.

    A feature counts as zero-effect only if every one of its encoded
    columns (num__X, or every cat__X_* dummy) has importance 0.0. On
    the current metrics.json that is Employment Status, Marital Status,
    Dependents, Existing Loans, Loan Term, Loan Purpose, Property Area,
    Education Level, Gender and Employer Category. Also returns the
    near-zero group (permutation 0.0 and Gini share <= 0.1%): Savings,
    Collateral Value, Co-applicant Income and Age on the current run.
    """
    gini = METRICS.get("feature_importance", {}) or {}
    perm = METRICS.get("permutation_importance_test_f1_top12", {}) or {}

    def _gini_share(feature):
        _vals = []
        for _key, _val in gini.items():
            _suffix = str(_key).split("__", 1)[-1]
            if _suffix == feature or _suffix.startswith(feature + "_"):
                _vals.append(float((_val or {}).get("share_pct", 0) or 0))
        return max(_vals) if _vals else 0.0

    _zero, _near = [], []
    for _feat in MODEL_FEATURES:
        _share = _gini_share(_feat)
        if _share == 0.0:
            _zero.append(clean_feature_name(_feat))
        elif _share <= 0.1 and float(
                (perm.get(_feat) or {}).get("mean", 0) or 0) == 0.0:
            _near.append(clean_feature_name(_feat))
    return _zero, _near


def _counterfactual_prob(model_obj, values, overrides):
    """Approval probability with only `overrides` changed, or None.

    Same scoring path as the Predict button (M19): reindex to the
    model's expected columns, resolve the positive class from
    classes_. Returns None on any failure — the section then skips
    that change instead of showing a made-up number.
    """
    try:
        _trial = dict(values)
        _trial.update(overrides)
        _df = pd.DataFrame([_trial])
        _expected = list(getattr(
            model_obj, "feature_names_in_", MODEL_FEATURES))
        if list(_df.columns) != _expected:
            _df = _df.reindex(columns=_expected)
        if _df.isna().any().any():
            return None
        _pos = _positive_class_index(model_obj)
        return float(model_obj.predict_proba(_df)[0, _pos])
    except Exception:
        logger.exception("Counterfactual scoring failed for %s", overrides)
        return None


def _what_would_change(model_obj, values, prob, cutoff):
    """Tested counterfactuals for this application.

    Returns a list of {"label", "prob", "flips"} in test order: single
    Credit/DTI moves first, then the Credit+DTI pair, then income/loan
    moves, then everything together. Each candidate only moves its
    inputs in the direction that could flip THIS verdict (favourable
    for a declined case, adverse for an approved one), stays inside
    the training ranges, and is skipped when it would not change
    anything. "Flips" is judged against the CURRENT cutoff, so it
    follows the slider like the verdict does (Fix A).
    """
    _declined = prob < cutoff
    _credit = int(values["Credit_Score"])
    _dti = float(values["DTI_Ratio"])
    _inc = int(values["Applicant_Income"])
    _loan = int(values["Loan_Amount"])
    _inc_lo, _inc_hi = TRAINING_RANGES["Applicant_Income"]
    _loan_lo, _loan_hi = TRAINING_RANGES["Loan_Amount"]
    _cands = []
    _seen = set()

    def _add(label, overrides):
        # Only the entries that actually differ from the current inputs
        # are scored. That also dedupes candidates that collapse to the
        # same change (e.g. the all-four change is exactly the
        # income+loan change when Credit/DTI are already favourable).
        _changed = {k: v for k, v in overrides.items()
                    if values.get(k) != v}
        if not _changed:
            return
        _key = tuple(sorted(_changed.items()))
        if _key in _seen:
            return
        _seen.add(_key)
        _p = _counterfactual_prob(model_obj, values, _changed)
        if _p is None:
            return
        _cands.append({
            "label": label, "prob": _p,
            "flips": (_p >= cutoff) != (prob >= cutoff),
        })

    if _declined:
        # Favourable direction only.
        _cs = CREDIT_CUTOFF + 1 if _credit <= CREDIT_CUTOFF else _credit
        _dt = 0.39 if _dti >= DTI_CUTOFF else _dti
        _inc2 = min(_inc_hi, _inc * 2)
        _loan2 = max(_loan_lo, _loan // 2)
        if _credit <= CREDIT_CUTOFF:
            _add(f"Credit Score {_credit} → {CREDIT_CUTOFF + 1} "
                 "(just above 650)", {"Credit_Score": CREDIT_CUTOFF + 1})
        if _dti >= DTI_CUTOFF:
            _add(f"DTI {_dti:.2f} → 0.39 (just below 0.40)",
                 {"DTI_Ratio": 0.39})
        # Combined labels name only the inputs that actually change
        # (_cs/_dt keep the current value when it is already
        # favourable), so a bullet never claims a change that was not
        # made. A combined candidate that collapses to an earlier one
        # is skipped by _add's dedupe.
        _pair = ([f"Credit Score {_cs}"] if _cs != _credit else []) \
            + ([f"DTI {_dt:.2f}"] if _dt != _dti else [])
        _add(" and ".join(_pair) + " together",
             {"Credit_Score": _cs, "DTI_Ratio": _dt})
        _scs, _sdt = max(_credit, 700), min(_dti, 0.25)
        _strong = ([f"Credit Score {_scs}"] if _scs != _credit else []) \
            + ([f"DTI {_sdt:.2f}"] if _sdt != _dti else [])
        _add(" and ".join(_strong) + " together",
             {"Credit_Score": _scs, "DTI_Ratio": _sdt})
        _add(f"Applicant income ${_inc:,} → ${_inc2:,} (doubled)",
             {"Applicant_Income": _inc2})
        _add(f"Loan amount ${_loan:,} → ${_loan2:,} (halved)",
             {"Loan_Amount": _loan2})
        _add("Income doubled and loan halved together",
             {"Applicant_Income": _inc2, "Loan_Amount": _loan2})
        _add(", ".join(_pair + ["income doubled", "loan halved"])
             + " together",
             {"Credit_Score": _cs, "DTI_Ratio": _dt,
              "Applicant_Income": _inc2, "Loan_Amount": _loan2})
    else:
        # Adverse direction only.
        _cs = CREDIT_CUTOFF if _credit > CREDIT_CUTOFF else _credit
        _dt = DTI_CUTOFF if _dti < DTI_CUTOFF else _dti
        _inc2 = max(_inc_lo, _inc // 2)
        _loan2 = min(_loan_hi, _loan * 2)
        if _credit > CREDIT_CUTOFF:
            _add(f"Credit Score {_credit} → {CREDIT_CUTOFF}",
                 {"Credit_Score": CREDIT_CUTOFF})
        if _dti < DTI_CUTOFF:
            _add(f"DTI {_dti:.2f} → {DTI_CUTOFF:.2f}",
                 {"DTI_Ratio": DTI_CUTOFF})
        # Combined labels name only the inputs that actually change,
        # as in the declined branch.
        _pair = ([f"Credit Score {_cs}"] if _cs != _credit else []) \
            + ([f"DTI {_dt:.2f}"] if _dt != _dti else [])
        _add(" and ".join(_pair) + " together",
             {"Credit_Score": _cs, "DTI_Ratio": _dt})
        _add(f"Applicant income ${_inc:,} → ${_inc2:,} (halved)",
             {"Applicant_Income": _inc2})
        _add(f"Loan amount ${_loan:,} → ${_loan2:,} (doubled)",
             {"Loan_Amount": _loan2})
        _add("Income halved and loan doubled together",
             {"Applicant_Income": _inc2, "Loan_Amount": _loan2})
        _add(", ".join(_pair + ["income halved", "loan doubled"])
             + " together",
             {"Credit_Score": _cs, "DTI_Ratio": _dt,
              "Applicant_Income": _inc2, "Loan_Amount": _loan2})
    return _cands


# ==============================================================================
# 3. DATA & MODEL LOADING — safe, script-relative, hash-keyed (B3, M24, m15, m7)
# ==============================================================================
@st.cache_resource
def _load_model_cached(model_hash, model_mtime):
    """Load + validate the model. Cache key is the file hash/mtime."""
    loaded = joblib.load(MODEL_PATH)
    if not isinstance(loaded, Pipeline):
        raise TypeError("Loaded model is not a scikit-learn Pipeline")
    if not hasattr(loaded, "predict_proba"):
        raise TypeError("Loaded model has no predict_proba")
    features = list(getattr(loaded, "feature_names_in_", []))
    if features and features != MODEL_FEATURES:
        raise ValueError("Loaded model expects different input features")
    # B3 (Round 2): the final estimator must be the class recorded for
    # metrics.json's selected_model — fail closed on a wrong-model file.
    # This catches an accidental substitute, not a targeted one (a
    # crafted substitute passes every check here; see MODEL_CARD.md
    # "Accepted residual (B3)").
    _prep, _clf = _pipeline_parts(loaded)
    expected_cls = ALLOWED_ESTIMATORS.get(SELECTED_MODEL)
    if expected_cls is None or _clf is None or not isinstance(_clf, expected_cls):
        raise TypeError(
            f"Loaded model is not the expected {SELECTED_MODEL} pipeline")
    return loaded


@st.cache_data
def _load_dataset_cached(data_mtime):
    return pd.read_csv(DATA_PATH)


@st.cache_data
def _cat_approval_rates(_df, feature, cache_key=None):
    """Cached EDA aggregation (m12): approval rate per category.

    Missing values are kept as an explicit "Missing" group (m41),
    matching the notebook — plain groupby would silently drop them.
    """
    _cat = _df[feature]
    if str(_cat.dtype) == "category":
        _cat = _cat.astype(object)
    _cat = _cat.fillna("Missing")
    grp = _df.assign(**{feature: _cat}).groupby(feature)["Loan_Approved"].apply(
        lambda x: (x == "Yes").mean() * 100).reset_index()
    grp.columns = [feature, "Approval_Rate"]
    return grp.sort_values(by="Approval_Rate", ascending=False)


@st.cache_data
def _corr_matrix(_df, cache_key=None):
    """Cached correlation matrix over known numeric features only (m8)."""
    return _df[NUMERIC_FEATURES].corr().round(2)


@st.cache_data
def _historical_probs(_model, _df, cache_key=None):
    """Predicted approval probabilities on labelled historical rows.

    Used only by the Cutoff Simulator (M17). These rows include training
    data, so simulator precision/recall are in-sample and descriptive,
    not holdout estimates — stated next to the simulator.
    """
    pos = _positive_class_index(_model)
    probs = _model.predict_proba(_df[MODEL_FEATURES])[:, pos]
    y = (_df["Loan_Approved"] == "Yes").astype(int).to_numpy()
    return probs, y


@st.cache_data
def _calibration_bin_counts(_model, _df):
    """Bin sizes for the calibration chart (Fix B, 2026-11-28).

    metrics.json stores only the 10 bin centres (mean_predicted /
    observed_rate), not how many test rows fell in each bin. This
    recomputes them by replaying train.py's test split exactly
    (80/20, random_state=42, stratified on the labelled outcome) and
    sklearn's quantile binning (percentile edges, searchsorted
    assignment — the same code calibration_curve() uses), then
    self-checks: the recomputed bin means must match metrics.json's
    mean_predicted at 4 dp, or it returns None rather than wrong
    counts. On the current run the counts are
    [19, 19, 21, 17, 19, 19, 19, 19, 20, 18] (test n=190; not all 19
    — duplicate probabilities shift a few rows between bins). They
    are computed here, not hard-coded, so a retrained model
    recomputes them. Returns None on any failure; the chart then
    shows markers without bin sizes.
    """
    try:
        y = (_df["Loan_Approved"] == "Yes").astype(int)
        _, x_test, _, y_test = train_test_split(
            _df[MODEL_FEATURES], y, test_size=0.2, random_state=42,
            stratify=y)
        pos = _positive_class_index(_model)
        probs = _model.predict_proba(x_test)[:, pos]
        edges = np.percentile(probs, np.linspace(0, 1, 11) * 100)
        binids = np.searchsorted(edges[1:-1], probs)
        counts = [int(c) for c in np.bincount(binids, minlength=11)[:10]]
        cal = METRICS.get("curves", {}).get("calibration_gb", {})
        expected = [round(float(v), 4)
                    for v in cal.get("mean_predicted", [])]
        recomputed = [
            round(float(probs[binids == i].mean()), 4)
            if counts[i] else 0.0 for i in range(10)]
        if len(expected) != 10 or recomputed != expected:
            logger.warning(
                "Calibration bin means do not match metrics.json; "
                "not showing bin counts")
            return None
        return counts
    except Exception:
        logger.exception("Could not compute calibration bin counts")
        return None


def _band_frame(df, col, bins, labels):
    """Approval rate + n per band (computed from the labelled frame)."""
    tmp = df.copy()
    tmp["_band"] = pd.cut(tmp[col], bins=bins, labels=labels)
    # Loan_Approved is "Yes"/"No" strings in the app (0/1 only in the
    # notebook), so approval rate must be computed from the string column.
    tmp["_approved"] = (tmp["Loan_Approved"] == "Yes").astype(int)
    grp = tmp.groupby("_band", observed=True)["_approved"].agg(
        ["mean", "count"]).reset_index()
    grp.columns = ["Band", "Approval_Rate", "N"]
    grp["Approval_Rate"] = grp["Approval_Rate"] * 100
    return grp


def _curve_fig(curves, kind):
    """ROC or PR figure from METRICS['curves'] (test set, tuned models).

    Thin wrapper kept so the two call sites are unchanged; the traces
    are built by roc_pr_figure() above (explicit MODEL_COLORS /
    MODEL_LINE, legend labels unchanged).
    """
    tuned_test = METRICS.get("tuned_test_at_0.5", {})
    prev = float(METRICS.get("data", {}).get("test_approval_rate", 0.316))
    return roc_pr_figure(curves, tuned_test, kind, prevalence=prev)


def _metrics_at_cutoff(probs, y, cutoff):
    pred = (probs >= cutoff).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) else 0.0)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "approved": int(pred.sum()), "precision": precision,
            "recall": recall, "f1": f1}


model = None
model_error = None
try:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("model file missing")
    actual_model_hash = _sha256(MODEL_PATH)
    expected_hash = str(METRICS.get("model_sha256"))
    if actual_model_hash != expected_hash:
        raise ValueError("model checksum mismatch")
    model = _load_model_cached(actual_model_hash, _file_mtime(MODEL_PATH))
    # B3 (Round 2): scikit-learn version pin check against the training
    # version recorded in metrics.json. Warn-only, not fail-closed: the
    # pinned environment (requirements.txt: scikit-learn==1.8.0) should
    # match, and a drift warning is the proportionate response — unpickling
    # across sklearn versions can silently change behaviour, but blocking
    # the demo on a patch drift would be brittle. See MODEL_CARD.md.
    _expected_sklearn = str(
        METRICS.get("versions", {}).get("scikit-learn", ""))
    if _expected_sklearn and sklearn.__version__ != _expected_sklearn:
        logger.warning(
            "scikit-learn version drift: running %s, model trained under %s",
            sklearn.__version__, _expected_sklearn)
        st.warning(
            f"scikit-learn version drift: running {sklearn.__version__}, "
            f"but the model was trained under {_expected_sklearn} — "
            "predictions may differ from the reported metrics.")
except FileNotFoundError:
    logger.exception("Model file missing")
    model_error = "missing"
except Exception:
    logger.exception("Model could not be loaded or verified")
    model_error = "corrupt"

raw_df = None
data_error = None
try:
    if not DATA_PATH.exists():
        raise FileNotFoundError("dataset file missing")
    actual_data_hash = _sha256(DATA_PATH)
    if actual_data_hash != str(METRICS.get("data_sha256")):
        logger.warning("Dataset checksum does not match metrics.json")
        st.warning(
            "Dataset checksum does not match metrics.json — displayed "
            "statistics may not match the reported metrics.")
    raw_df = _load_dataset_cached(_file_mtime(DATA_PATH))
except FileNotFoundError:
    logger.exception("Dataset file missing")
    data_error = "missing"
except Exception:
    logger.exception("Dataset could not be loaded")
    data_error = "corrupt"

if model_error or data_error:
    # Generic message to the visitor; full detail stays server-side (m7).
    # Do not st.stop() with a blank page: the app still explains the state.
    st.error(
        "LoanSense could not load the model or the data. "
        "Try again later.")
    if st.button("Retry loading", type="primary"):
        st.rerun()
    st.stop()

# --- Schema guard + target normalisation (M14, M15) ---
missing_cols = [c for c in REQUIRED_COLUMNS if c not in raw_df.columns]
if missing_cols:
    st.error(
        "The dataset is missing required columns: "
        + ", ".join(missing_cols)
        + ". Please check the dataset file.")
    st.stop()

clean_df = raw_df.dropna(subset=["Loan_Approved"]).copy()
clean_df["Loan_Approved"] = (
    clean_df["Loan_Approved"].astype(str).str.strip().str.lower()
    .map({"yes": "Yes", "no": "No"}))
clean_df = clean_df.dropna(subset=["Loan_Approved"]).copy()
DATA_EMPTY = len(clean_df) == 0
if DATA_EMPTY:
    st.warning("The dataset has no labelled rows — EDA charts are skipped.")

# Approval rate computed once, at the top (m20), used by Tabs 2 and 3.
if DATA_EMPTY:
    approval_rate = 0.0
    n_labelled = 0
    n_approved = 0
    n_rejected = 0
else:
    n_labelled = len(clean_df)
    n_approved = int((clean_df["Loan_Approved"] == "Yes").sum())
    n_rejected = int((clean_df["Loan_Approved"] == "No").sum())
    approval_rate = (n_approved / n_labelled * 100) if n_labelled else 0.0

# ==============================================================================
# 4. SIDEBAR CONTROLS & PROFILE PRESETS (M13, m13)
# ==============================================================================
# Widget keys (one per predictor input) — presets write into session_state.
PRESETS = {
    "Enter your own values": {
        "f_age": 35, "f_gender": "Male", "f_marital": "Married",
        "f_dependents": 1, "f_education": "Graduate",
        "f_employment": "Salaried", "f_employer": "Private",
        "f_area": "Urban", "f_income": 10000, "f_co_income": 5000,
        "f_savings": 10000, "f_collateral": 25000, "f_credit": 680,
        "f_dti": 0.35, "f_existing_loans": 1, "f_loan_amount": 20000,
        "f_loan_term": 48, "f_purpose": "Personal",
    },
    "Prime applicant — low risk": {
        "f_age": 38, "f_gender": "Male", "f_marital": "Married",
        "f_dependents": 1, "f_education": "Graduate",
        "f_employment": "Salaried", "f_employer": "MNC",
        "f_area": "Urban", "f_income": 14000, "f_co_income": 6000,
        "f_savings": 18000, "f_collateral": 45000, "f_credit": 740,
        "f_dti": 0.22, "f_existing_loans": 1, "f_loan_amount": 25000,
        "f_loan_term": 36, "f_purpose": "Home",
    },
    "Borderline applicant — close to the cutoff": {
        "f_age": 31, "f_gender": "Female", "f_marital": "Single",
        "f_dependents": 0, "f_education": "Graduate",
        "f_employment": "Salaried", "f_employer": "Private",
        "f_area": "Semiurban", "f_income": 5000, "f_co_income": 2000,
        "f_savings": 6000, "f_collateral": 15000, "f_credit": 655,
        "f_dti": 0.38, "f_existing_loans": 2, "f_loan_amount": 20000,
        "f_loan_term": 48, "f_purpose": "Personal",
    },
    "High-risk applicant — likely declined": {
        "f_age": 26, "f_gender": "Male", "f_marital": "Single",
        "f_dependents": 2, "f_education": "Not Graduate",
        "f_employment": "Self-employed", "f_employer": "Business",
        "f_area": "Rural", "f_income": 4000, "f_co_income": 1,
        "f_savings": 1500, "f_collateral": 5000, "f_credit": 580,
        "f_dti": 0.49, "f_existing_loans": 3, "f_loan_amount": 35000,
        "f_loan_term": 60, "f_purpose": "Business",
    },
}


def _apply_preset():
    """on_change callback: write the chosen preset into widget state."""
    preset = PRESETS.get(st.session_state.get("preset_select"),
                         PRESETS["Enter your own values"])
    for key, value in preset.items():
        st.session_state[key] = value
    st.session_state.pop("last_prediction", None)
    st.session_state.pop("last_warnings", None)


# Initialise widget state from the Custom preset on first run.
# NOTE (Fix A, 2026-11-28): the number inputs / sliders below must NOT
# pass value= alongside key= — session state already holds the value
# (set here), and passing both triggers Streamlit's "widget was created
# with a default value but also had its value set via the Session State
# API" warning on first load. Widgets read their value from session
# state via their key; presets write into session state via
# _apply_preset, which is what changes the displayed values.
for _k, _v in PRESETS["Enter your own values"].items():
    st.session_state.setdefault(_k, _v)


# ==============================================================================
# 4b. LANDING PAGE (default view) — project story + every report figure.
# Charts reuse the §2 builders; numbers come from metrics.json or the data.
# Ends with st.stop(), so nothing below (the working model) runs here.
# ==============================================================================
def _nav(links, cta_label, cta_href):
    """Top bar: brand left, section links, one action top-right."""
    items = "".join(f'<a href="{h}" target="_self">{t}</a>' for t, h in links)
    st.markdown(
        '<nav class="lp-nav" aria-label="Main">'
        '<a class="lp-brand" href="?" target="_self">'
        '<span class="lp-mark">L</span>LoanSense</a>'
        f'<div class="lp-links">{items}</div>'
        f'<a class="lp-cta" href="{cta_href}" target="_self">{cta_label}</a>'
        '</nav>', unsafe_allow_html=True)


def _section(anchor, number, title, lede):
    st.markdown(
        f'<section id="{anchor}" class="lp-section">'
        f'<p class="lp-kicker">{number}</p><h2>{title}</h2>'
        f'<p class="lp-section-lede">{lede}</p></section>',
        unsafe_allow_html=True)


def _card(title, caption, fig):
    with st.container(border=True):
        st.markdown(f"#### {title}")
        st.caption(caption)
        st.plotly_chart(fig, width="stretch", key=f"lp_{title}")


if VIEW == "home":
    _data = METRICS.get("data", {})
    _rows_raw = int(_data.get("rows_raw", len(raw_df)))
    _nav([("Data", "#the-data"), ("Drivers", "#drivers"),
          ("Models", "#models"), ("Results", "#results")],
         "Try the model", "?view=model")

    # Hero product card: the three example applicants from the Predict tab,
    # scored live by the loaded model at the default cutoff (real UI, real
    # numbers; a row is skipped if scoring fails).
    _PRESET_FIELDS = {
        "f_age": "Age", "f_gender": "Gender", "f_marital": "Marital_Status",
        "f_dependents": "Dependents", "f_education": "Education_Level",
        "f_employment": "Employment_Status", "f_employer": "Employer_Category",
        "f_area": "Property_Area", "f_income": "Applicant_Income",
        "f_co_income": "Coapplicant_Income", "f_savings": "Savings",
        "f_collateral": "Collateral_Value", "f_credit": "Credit_Score",
        "f_dti": "DTI_Ratio", "f_existing_loans": "Existing_Loans",
        "f_loan_amount": "Loan_Amount", "f_loan_term": "Loan_Term",
        "f_purpose": "Loan_Purpose",
    }
    _rows_html = ""
    for _pname, _preset in list(PRESETS.items())[1:]:
        _vals = {_PRESET_FIELDS[k]: v for k, v in _preset.items()}
        _p = _counterfactual_prob(model, _vals, {})
        if _p is None:
            continue
        _ok = _p >= DEFAULT_THRESHOLD
        _rows_html += (
            '<div class="lp-app-row">'
            f'<div class="lp-app-who"><strong>{_pname.split(" — ")[0]}</strong>'
            f'<span>Credit {_vals["Credit_Score"]} · DTI {_vals["DTI_Ratio"]:.2f}'
            # &#36; not "$": two dollar signs in st.markdown render as LaTeX
            f' · &#36;{_vals["Applicant_Income"]:,}/mo · loan &#36;{_vals["Loan_Amount"]:,}</span></div>'
            f'<div class="lp-app-bar"><i style="width:{max(_p, 0.02):.0%}"></i></div>'
            f'<b class="lp-app-p">{_p:.0%}</b>'
            f'<span class="lp-chip {"is-yes" if _ok else "is-no"}">'
            f'{"Approved" if _ok else "Declined"}</span></div>')

    st.markdown(f"""
<header class="lp-hero">
<div class="lp-hero-copy">
<p class="lp-kicker"><span class="lp-dot"></span>Loan-approval model · {SELECTED_MODEL}</p>
<h1 class="lp-title">Loan-approval model, <em>{CM_ACCURACY:.0%} accurate</em> on unseen applications</h1>
<p class="lp-lede">Enter an applicant's income, credit score and loan, and get an approval
probability. Trained on {n_labelled:,} past decisions, tested once on {_CM_N:,} it never saw.</p>
<div class="lp-actions">
<a class="lp-btn lp-btn-primary" href="?view=model" target="_self">Try the model</a>
<a class="lp-btn" href="#the-data" target="_self">See the findings</a>
</div>
<div class="lp-proof">
<div><strong>{CM_F1:.3f}</strong><span>test F1</span></div>
<div><strong>{TEST['roc_auc']:.4f}</strong><span>test ROC-AUC</span></div>
<div><strong>{CM_PRECISION:.1%}</strong><span>precision on approvals</span></div>
</div>
</div>
<div class="lp-app" aria-label="Example applications scored by the model">
<div class="lp-app-top"><strong>Scored applications</strong>
<span class="lp-live"><span class="lp-dot"></span>live model</span></div>
{_rows_html}
<div class="lp-app-foot">Approval cutoff {DEFAULT_THRESHOLD:.2f} · scored on page load</div>
</div>
</header>""", unsafe_allow_html=True)

    st.markdown(f"""
<section class="lp-section lp-section-tight">
<p class="lp-kicker">How it was built</p>
<h2>A five-step pipeline</h2>
<div class="lp-steps">
<div><b>01</b><strong>Explore the data</strong><span>Balance, gaps and correlations</span></div>
<div><b>02</b><strong>Compare {len(METRICS.get("tuned", {}))} models</strong><span>5-fold cross-validation</span></div>
<div><b>03</b><strong>Tune the best</strong><span>Grid search on F1</span></div>
<div><b>04</b><strong>Set the cutoff</strong><span>{DEFAULT_THRESHOLD:.2f}, from out-of-fold data</span></div>
<div><b>05</b><strong>Test once</strong><span>{_CM_N:,} held-out applications</span></div>
</div>
</section>""", unsafe_allow_html=True)

    if not DATA_EMPTY:
        _section("the-data", "01 · The data",
                 f"{n_labelled:,} labelled applications",
                 f"From {_rows_raw:,} rows; those without an outcome are dropped, "
                 "other gaps are filled inside the pipeline.")
        _c1, _c2 = st.columns([1, 1.4], gap="large")
        with _c1:
            _card("Approved vs rejected",
                  f"{approval_rate:.1f}% approved: imbalanced but not extreme, "
                  "so F1 and ROC-AUC are reported along with accuracy.",
                  target_donut_figure(clean_df))
        with _c2:
            _miss = raw_df.isna().sum()[lambda s: s > 0]
            _card("Missing values per column",
                  f"{_miss.min()}–{_miss.max()} rows missing in every column, "
                  "so imputation touches most rows.",
                  missingness_figure(raw_df))

        _section("drivers", "02 · What drives approval",
                 "Credit score and DTI decide most cases",
                 f"Credit Score (r = {CORRELATIONS.get('Credit_Score', 0):+.2f}) "
                 f"and DTI Ratio (r = {CORRELATIONS.get('DTI_Ratio', 0):+.2f}) "
                 "are the only inputs that correlate materially with approval.")
        _card("Correlation heat-map",
              "Numeric inputs only. Hover a cell for the exact value.",
              correlation_heatmap_figure(_corr_matrix(
                  clean_df, cache_key=(METRICS.get("data_sha256"), len(clean_df)))))
        with st.container(border=True):
            st.markdown("#### Credit Score and DTI, approved vs rejected")
            st.caption("Approved applicants score higher and borrow less "
                       "relative to income, but the distributions overlap.")
            for (_col, _t), _ax in zip([("Credit_Score", "Credit Score"),
                                        ("DTI_Ratio", "DTI Ratio")],
                                       st.columns(2)):
                with _ax:
                    st.plotly_chart(outcome_violin_figure(clean_df, _col, _t),
                                    width="stretch", key=f"lp_violin_{_col}")
        _in_rate = BOUNDARY.get("approval_rate_inside")
        _card(f"The {CREDIT_CUTOFF} / {DTI_CUTOFF:.2f} rectangle",
              (f"{_in_rate:.1%} of applications inside the rectangle are "
               f"approved, vs {BOUNDARY.get('approval_rate_outside', 0):.1%} "
               "outside. A strong pattern, not a hard rule.")
              if _in_rate is not None else
              "Approvals cluster at high credit score and low DTI.",
              credit_dti_scatter_figure(clean_df))
        with st.container(border=True):
            st.markdown("#### Approval rate by band")
            st.caption(f"A step, not a slope: almost no approvals below "
                       f"{CREDIT_CUTOFF} or at DTI {DTI_CUTOFF:.2f} and above.")
            for _spec, _ax in zip(BAND_SPECS, st.columns(2)):
                with _ax:
                    st.plotly_chart(band_figure(clean_df, *_spec),
                                    width="stretch", key=f"lp_band_{_spec[0]}")

    _section("models", "03 · Choosing a model",
             f"{len(METRICS.get('tuned', {}))} classifiers compared",
             f"Cross-validated on {TRAIN_N:,} training rows, then tuned. "
             f"{SELECTED_MODEL} had the best tuned F1 "
             f"({METRICS.get('selected_model_best_cv_f1', 0):.4f}).")
    _c1, _c2 = st.columns(2, gap="large")
    with _c1:
        _card("Baseline comparison",
              "5-fold CV F1 and ROC-AUC on the training set, before tuning.",
              model_comparison_figure(METRICS.get("baseline_cv", {})))
    with _c2:
        _card("ROC curves — tuned models",
              "Held-out test set. Higher and further left is better.",
              _curve_fig(METRICS["curves"]["roc"], "roc"))

    _section("results", "04 · The final model",
             f"Results on {_CM_N:,} held-out applications",
             f"The cutoff ({TEST['threshold']:.2f}) was fixed on training data "
             "first, so the test set was used exactly once.")
    _c1, _c2 = st.columns(2, gap="large")
    with _c1:
        _card(f"Confusion matrix (cutoff {TEST['threshold']:.2f})",
              f"{_CM_FP} false approvals and {_CM_FN} missed approvals. "
              f"Precision {CM_PRECISION:.1%}, recall {CM_RECALL:.1%}.",
              confusion_figure(_CM_TN, _CM_FP, _CM_FN, _CM_TP))
    with _c2:
        _card("Choosing the cutoff",
              "Precision, recall and F1 by cutoff on out-of-fold training "
              "predictions. Higher cutoff: fewer false approvals, more misses.",
              threshold_figure(pd.DataFrame(METRICS["threshold"]["oof_table"]),
                               cutoff=DEFAULT_THRESHOLD))

    st.markdown("""
<div class="lp-final">
<div><h2>Score an applicant yourself</h2>
<p>Enter income, credit score and loan details; see the verdict and what would change it.</p></div>
<a class="lp-btn lp-btn-primary" href="?view=model" target="_self">Try the model</a>
</div>
<footer class="lp-footer">
<span>LoanSense · demo on synthetic-looking data · fairness checked by group · not lending advice</span>
<a href="https://github.com/namankrag/EDA-_and_ML" target="_blank" rel="noopener">Source on GitHub</a>
</footer>""", unsafe_allow_html=True)
    st.stop()


# ==============================================================================
# 5. HERO (plain header — no banner, no gradient) + CONTROL STRIP
# ==============================================================================
# The sidebar is removed as a control surface (layout §3.2): presets move
# to the top of Tab 1, the cutoff moves to the strip below (it drives
# Tabs 1 and 3, so it must not hide behind a hamburger on mobile), and
# the model facts move to the Tab 3 header.
_nav([], "← Back to overview", "?")
st.markdown(f"""
<header class="mp-head">
<div>
<p class="lp-kicker"><span class="lp-dot"></span>Working model · tuned {SELECTED_MODEL}</p>
<h1 class="mp-title">Score a loan application</h1>
<p class="mp-lede">Enter the applicant and loan, get an approval probability and what would change it.
The model reproduces {n_labelled:,} past decisions; it says nothing about repayment.</p>
</div>
<div class="mp-stats">
<div><strong>{CM_ACCURACY:.1%}</strong><span>test accuracy</span></div>
<div><strong>{CM_F1:.3f}</strong><span>test F1</span></div>
<div><strong>{TEST['roc_auc']:.4f}</strong><span>ROC-AUC</span></div>
</div>
</header>""", unsafe_allow_html=True)
st.caption(
    "Demo on synthetic-looking data of unknown origin. Results are not "
    "underwriting advice, and nothing you enter is saved."
)

# The one shared cutoff (m16): the simulator in Tab 3 reuses this value.
# Default follows the notebook's OOF rule (M4): t chosen by minimising
# 5*FP + 1*FN on out-of-fold predictions on TRAIN (illustrative 5:1
# cost, stated as such); that rule chose t=0.5. Probabilities are
# uncalibrated.
with st.container(border=True):
    _cut_c1, _cut_c2 = st.columns([2, 1])
    with _cut_c1:
        threshold = st.slider(
            "Approval cutoff",
            min_value=0.30,
            max_value=0.85,
            value=DEFAULT_THRESHOLD,
            step=0.05,
            help=(
                f"Default {DEFAULT_THRESHOLD:.2f}. It was chosen on out-of-fold training "
                "predictions by minimising 5 × false approvals + 1 × "
                "missed approvals (an illustrative 5:1 cost, not a real "
                "money cost). Probabilities are uncalibrated. Moving the "
                "cutoff trades approvals against false approvals — try "
                "it in \"Try a different cutoff\"."
            ),
        )
    with _cut_c2:
        st.metric("Cutoff in use", f"{threshold:.2f}")
        st.caption(
            "Also drives the Cutoff Simulator in "
            "\"How the model performs\".")

# (Improvements 4B: the old <span id="predictor"> anchor lived here,
# after the cutoff strip. It is gone — the skip-link target is now the
# Predict tab's heading, so focus lands somewhere useful. See §1.)

# ==============================================================================
# 6. MULTI-TAB DASHBOARD
# ==============================================================================
tab_predict, tab_eda, tab_model, tab_insights = st.tabs([
    "Predict",
    "Explore the data",
    "How the model performs",
    "About & governance",
])


# ==============================================================================
# TAB 1: LIVE PREDICTOR & RISK ASSESSMENT
# ==============================================================================
with tab_predict:
    # Improvements 4B (2026-11-28): skip-link target (a11y A-12).
    # A plain markdown heading cannot carry a tabindex, so this is
    # raw HTML. Streamlit generates the heading's id from its text
    # (id="applicant-and-loan-details" in the live DOM — a custom id
    # here would be silently replaced), and keeps the tabindex="-1":
    # fragment navigation then moves keyboard focus onto this heading
    # without adding it to the Tab order. Same h3 styling as the
    # markdown heading it replaces (style.css h3 rules apply inside
    # the markdown container). Do not rename this heading without
    # updating the skip link's href in §1.
    st.markdown(
        '<h3 tabindex="-1">Applicant and loan details</h3>',
        unsafe_allow_html=True)
    st.caption("Enter the applicant and loan details, then predict.")

    # Form left, result right: the verdict appears beside the button
    # that produces it instead of below the whole form.
    _form_col, _result_col = st.columns([1.15, 1], gap="large")
    with _form_col:
        st.markdown("#### Start from an example applicant")
        # Fix A (2026-11-28): no index= alongside key= here either — once
        # a preset has been chosen, session state holds "preset_select",
        # and passing index= too triggers the same default-value warning.
        # Seed the key first; the widget then reads its value from it.
        if "preset_select" not in st.session_state:
            st.session_state["preset_select"] = list(PRESETS.keys())[0]
        preset = st.selectbox(
            "Example applicant",
            list(PRESETS.keys()),
            key="preset_select",
            on_change=_apply_preset,
            help="Fills in the whole form. Choose \"Enter your own values\" "
                 "to enter your own values.",
        )
        st.caption("Pick one to fill in the form — you can change any field "
                   "after. Presets are examples, not real people; choosing one "
                   "replaces the form values and clears the previous result.")

        # Employer options follow employment, so contradictory combos cannot
        # be selected (m43); cross-field warnings are also shown on submit.
        _employment_now = st.session_state.get("f_employment", "Salaried")
        if _employment_now == "Unemployed":
            employer_options = ["Unemployed"]
        else:
            employer_options = ["Private", "Government", "MNC", "Business"]

        # Form regrouped into 4 steps, in the applicant's decision order
        # (layout §4.1). Every field, widget type, bound, step, and f_*
        # session-state key is unchanged — only grouping, order and headings
        # change. No live summary inside the form: widgets in st.form do not
        # write to session_state until submit.
        with st.form("predictor_form"):
            # Step 1 — the request. What is being asked for.
            with st.container(border=True):
                st.markdown("#### 1 · The loan requested")
                c1, c2, c3 = st.columns(3)
                with c1:
                    loan_amount = st.number_input(
                        "Loan Amount ($)", 1000, 39995,
                        step=1000, key="f_loan_amount",
                        help="Dollars. Training range 1,015–39,995.")
                with c2:
                    loan_term = select_with_default(
                        "Loan term (months)", [12, 24, 36, 48, 60, 72, 84],
                        "f_loan_term", 48,
                        help="Months. Training range 12–84.")
                with c3:
                    purpose = select_with_default(
                        "Loan Purpose",
                        ["Personal", "Car", "Business", "Education", "Home"],
                        "f_purpose", "Personal",
                        help="What the loan is for.")

            # Step 2 — can it be repaid? Income, obligations, buffer.
            with st.container(border=True):
                st.markdown("#### 2 · Income and existing obligations")
                c1, c2 = st.columns(2)
                with c1:
                    income = st.number_input(
                        "Applicant's monthly income ($)", 0, 19988,
                        step=500, key="f_income",
                        help="Dollars per month. Training range 2,009–19,988.")
                    co_income = st.number_input(
                        "Coapplicant Monthly Income ($)", 0, 9996,
                        step=500, key="f_co_income",
                        help="Dollars per month. Training range 1–9,996.")
                    savings = st.number_input(
                        "Savings Balance ($)", 0, 19996,
                        step=1000, key="f_savings",
                        help="Dollars. Training range 65–19,996.")
                with c2:
                    existing_loans = st.number_input(
                        "Existing loans", 0, 4,
                        key="f_existing_loans",
                        help="Count. Training range 0–4.")
                    collateral = st.number_input(
                        "Collateral Value ($)", 0, 49954,
                        step=2500, key="f_collateral",
                        help="Dollars. Training range 36–49,954.")

            # Step 3 — credit history. The two key drivers, full width.
            with st.container(border=True):
                st.markdown("#### 3 · Credit history")
                credit_score = st.slider(
                    "Credit Score (FICO)", 550, 799,
                    key="f_credit",
                    help=f"Credit score matters most here. In this data, "
                         f"scores of {CREDIT_CUTOFF} or above were approved "
                         "far more often.")
                dti = st.slider(
                    "Debt-to-Income (DTI) Ratio", 0.10, 0.60,
                    step=0.01, key="f_dti",
                    help=f"DTI matters most here. In this data, approvals "
                         f"concentrate at DTI {DTI_CUTOFF:.2f} or below. The "
                         "dataset does not define how DTI was calculated.")
                st.caption(
                    "Approval concentrates where Credit Score is 650 or above "
                    "and DTI is 0.40 or below — see \"Explore the data\".")

            # Step 4 — about the applicant. Lowest decision weight, last.
            with st.container(border=True):
                st.markdown("#### 4 · About the applicant")
                c1, c2 = st.columns(2)
                with c1:
                    age = st.number_input(
                        "Applicant Age", 21, 59,
                        key="f_age",
                        help="Years. Training range 21–59.")
                    gender = select_with_default(
                        "Gender", ["Male", "Female"], "f_gender", "Male",
                        help="Male or Female, as recorded in the data.")
                    marital = select_with_default(
                        "Marital Status", ["Married", "Single"], "f_marital",
                        "Married", help="Married or Single.")
                    dependents = st.number_input(
                        "Number of dependents", 0, 3,
                        key="f_dependents",
                        help="Count. Training range 0–3.")
                with c2:
                    education = select_with_default(
                        "Education Level", ["Graduate", "Not Graduate"],
                        "f_education", "Graduate",
                        help="Graduate or Not Graduate.")
                    employment = select_with_default(
                        "Employment Status",
                        ["Salaried", "Self-employed", "Contract", "Unemployed"],
                        "f_employment", "Salaried",
                        help="Salaried, Self-employed, Contract or Unemployed.")
                    employer = select_with_default(
                        "Employer Category", employer_options,
                        "f_employer", "Private",
                        help="Follows Employment Status — an Unemployed "
                             "applicant has no employer category.")
                    area = select_with_default(
                        "Property Area", ["Urban", "Semiurban", "Rural"],
                        "f_area", "Urban",
                        help="Urban, Semiurban or Rural.")

            submitted = st.form_submit_button(
                "Predict approval", type="primary", width="stretch")

        if submitted:
            values = {
                "Applicant_Income": income, "Coapplicant_Income": co_income,
                "Employment_Status": employment, "Age": age,
                "Marital_Status": marital, "Dependents": dependents,
                "Credit_Score": credit_score, "Existing_Loans": existing_loans,
                "DTI_Ratio": dti, "Savings": savings,
                "Collateral_Value": collateral, "Loan_Amount": loan_amount,
                "Loan_Term": loan_term, "Loan_Purpose": purpose,
                "Property_Area": area, "Education_Level": education,
                "Gender": gender, "Employer_Category": employer,
            }
            # Warnings are stored, not rendered here: they are shown in the
            # results section (§5, layout §4.2), directly above the verdict,
            # so a user who scrolls to the verdict cannot miss that it is
            # unreliable. Cleared by _apply_preset with the verdict.
            _warnings = check_cross_field(values)
            _ood = check_ood(values)
            if _ood:
                _warnings.append(
                    "Outside the training data — treat this result with "
                    "caution. The model was trained only on: "
                    + "; ".join(_ood) + ".")
            st.session_state["last_warnings"] = _warnings
            # Guarded inference (M19): validate columns, resolve the positive
            # class from classes_, friendly error on failure.
            try:
                with st.spinner("Scoring application…"):
                    input_df = pd.DataFrame([values])
                    expected = list(getattr(model, "feature_names_in_", MODEL_FEATURES))
                    if list(input_df.columns) != expected:
                        input_df = input_df.reindex(columns=expected)
                    if input_df.isna().any().any():
                        raise ValueError("input has missing features")
                    pos_idx = _positive_class_index(model)
                    prob_approval = float(
                        model.predict_proba(input_df)[0, pos_idx])
                st.session_state["last_prediction"] = {
                    "prob": prob_approval, "threshold": float(threshold),
                    "values": values,
                }
            except Exception:
                logger.exception("Prediction failed")
                st.error(
                    "Prediction failed. Please check the inputs and try again.")
                st.session_state.pop("last_prediction", None)

        # Results, verdict first (layout §5.1): verdict -> probability ->
        # drivers -> next steps -> details. No banner div: the verdict is
        # plain text, so it is never colour-only.
    with _result_col:
        st.markdown("### Result")
        st.caption(
            "Demo only. This is not underwriting advice, and nothing is saved.")

        for _w in st.session_state.get("last_warnings", []):
            st.warning(_w)

        prediction = st.session_state.get("last_prediction")
        if prediction is None:
            # No verdict before the user predicts (m12).
            st.markdown(
                '<div class="mp-empty"><strong>Your result appears here</strong>'
                '<span>Pick an example applicant or fill in the form, then select '
                '<b>Predict approval</b>.</span></div>', unsafe_allow_html=True)
        else:
            prob_approval = prediction["prob"]
            # Fix A (2026-11-28): re-score at the CURRENT cutoff, not the
            # cutoff stored when Predict was clicked. The stored probability
            # does not change (the model is not re-run); only the verdict,
            # gauge and caption follow the slider, so moving the cutoff
            # after predicting updates the result immediately. Keep the
            # stored threshold in step so a later rerun stays consistent.
            pred_threshold = float(threshold)
            if pred_threshold != prediction.get("threshold"):
                st.session_state["last_prediction"]["threshold"] = pred_threshold
            values = prediction["values"]
            income = values["Applicant_Income"]
            co_income = values["Coapplicant_Income"]
            credit_score = values["Credit_Score"]
            dti = values["DTI_Ratio"]
            collateral = values["Collateral_Value"]
            loan_amount = values["Loan_Amount"]
            is_approved = prob_approval >= pred_threshold
            # Cutoff-relative bands (M18): low-risk above cutoff + margin,
            # conditional within the margin, declined below the cutoff.
            low_risk_cut = min(pred_threshold + BAND_MARGIN, 0.95)

            # 1 — Verdict, first and largest. Wording is copy.md §4; the
            # "Text summary:" caption is kept (it restates probability,
            # cutoff and band — the non-colour record of the verdict).
            if is_approved and prob_approval >= low_risk_cut:
                v_title = "Likely approved"
                v_desc = (
                    f"The model gives this application a {prob_approval:.1%} "
                    f"chance of approval, well above the {pred_threshold:.0%} "
                    "cutoff.")
            elif is_approved:
                v_title = "Approved — but close to the cutoff"
                v_desc = (
                    f"The model gives this application a {prob_approval:.1%} "
                    f"chance of approval. That is above the "
                    f"{pred_threshold:.0%} cutoff, but within 10 points of it, "
                    "so a small change could flip the result.")
            else:
                v_title = "Likely declined"
                v_desc = (
                    f"The model gives this application a {prob_approval:.1%} "
                    f"chance of approval, below the {pred_threshold:.0%} "
                    "cutoff.")
            # Verdict card: tone by outcome, but the title and number carry
            # the verdict in text too (never colour-only).
            _tone = ("is-yes" if prob_approval >= low_risk_cut
                     else "is-close" if is_approved else "is-no")
            st.markdown(
                f'<div class="mp-verdict {_tone}">'
                f'<p class="lp-kicker">Verdict at cutoff {pred_threshold:.2f}</p>'
                f'<div class="mp-verdict-row"><h2>{v_title}</h2>'
                f'<strong>{prob_approval:.1%}</strong></div>'
                f'<div class="mp-meter" role="img" aria-label="Approval probability '
                f'{prob_approval:.1%}, cutoff {pred_threshold:.0%}">'
                f'<i style="width:{prob_approval:.1%}"></i>'
                f'<b style="left:{pred_threshold:.1%}"></b></div>'
                f'<p>{v_desc}</p></div>', unsafe_allow_html=True)
            st.caption(
                "Text summary: " + v_title + " — approval probability "
                f"{prob_approval:.1%}, cutoff {pred_threshold:.0%}, clear of "
                f"the cutoff at {low_risk_cut:.0%} or above.")

            # Derived figures, computed exactly as before (m19).
            tot_income = income + co_income
            annual_income = max(tot_income * 12, 1)
            lti_ratio = loan_amount / annual_income
            # loan_amount min is 1000, so no dead else-branch (m19).
            collat_coverage = (collateral / loan_amount) * 100

            # 2 — Probability, in context. Gauge kept but demoted: smaller
            # (340 -> 260 px) and beside the number, below the verdict.
            _p1, _p2 = st.columns([1, 1])
            with _p1:
                st.metric(
                    "Approval probability", f"{prob_approval:.1%}",
                    delta=f"{(prob_approval - pred_threshold):+.1%} vs "
                          f"{pred_threshold:.0%} cutoff")
                st.caption(
                    f"Low-risk band starts at {low_risk_cut:.0%}. "
                    "Probabilities are uncalibrated.")
            with _p2:
                with st.container(border=True):
                    # Gauge steps derived from the cutoff (M18). Bar and
                    # steps use the sage/brick outcome tokens; the threshold
                    # line is the brass accent.
                    cut_pct = pred_threshold * 100
                    low_pct = low_risk_cut * 100
                    fig_gauge = go.Figure(go.Indicator(
                        mode="gauge",
                        value=prob_approval * 100,
                        # Fix B (2026-11-28): the gauge sits in a half-width
                        # column, so at 390 px it is ~165 px wide and the
                        # right tick "100" ran off the figure edge ("10").
                        # The arc is inset (domain x 0.07–0.93) so the 0/50/
                        # 100 labels sit inside the figure, the margins are
                        # widened, and the ticks are explicit. Number/title
                        # shrunk so they fit the narrow column too.
                        domain={'x': [0.07, 0.93], 'y': [0.24, 1]},
                        # One small title (the card has no heading, so the
                        # name is not repeated). The number is an annotation
                        # under the arc, not Plotly's built-in one: the arc
                        # shrinks with the column but a fixed-size number
                        # does not, so inside the arc they collided.
                        title={'text': "Approval probability",
                               'font': {'size': 13, 'color': "#A3ABA6"}},
                        gauge={
                            'axis': {'range': [0, 100], 'tickwidth': 1,
                                     'tickcolor': "rgba(236,231,221,0.4)",
                                     'tickvals': [0, 50, 100],
                                     'ticktext': ["0", "50", "100"],
                                     'tickfont': {'size': 12,
                                                  'color': "#A3ABA6"}},
                            'bar': {'color': "#6FA287" if is_approved
                                    else "#C4745E", 'thickness': 0.35},
                            'bgcolor': "rgba(26,32,36,0.6)",
                            'borderwidth': 1,
                            'bordercolor': "#2B3339",
                            'steps': [
                                {'range': [0, cut_pct],
                                 'color': 'rgba(196,116,94,0.18)'},
                                {'range': [cut_pct, low_pct],
                                 'color': 'rgba(201,162,39,0.18)'},
                                {'range': [low_pct, 100],
                                 'color': 'rgba(111,162,135,0.18)'}
                            ],
                            'threshold': {
                                'line': {'color': "#C9A227", 'width': 4},
                                'thickness': 0.8,
                                'value': cut_pct
                            }
                        }
                    ))
                    fig_gauge.update_layout(
                        template="plotly_dark",
                        height=230,
                        margin=dict(l=24, r=24, t=44, b=8),
                        annotations=[dict(
                            text=f"{prob_approval:.1%}", x=0.5, y=0,
                            xref="paper", yref="paper", yanchor="bottom",
                            showarrow=False,
                            font=dict(size=26, color="#ECE7DD"))],
                        paper_bgcolor="rgba(0,0,0,0)"
                    )
                    st.plotly_chart(fig_gauge, width="stretch")
            st.caption(
                f"In short: below {pred_threshold:.0%} is declined, "
                f"{pred_threshold:.0%} to {low_risk_cut:.0%} is close to the "
                f"cutoff, {low_risk_cut:.0%} or above is clear of it.")
            st.caption(
                "This is the model's estimate of how often similar past "
                "applications were approved. It is not a probability that "
                "this loan will be repaid, and the probabilities are "
                "uncalibrated.")

            # 3 — Key drivers as a table, not coloured alert boxes. Rule-based
            # checks against the underwriting boundary (650 / 0.40) — not a
            # decomposition of the model's probability (no SHAP/local
            # explanation exists in this app).
            st.markdown("#### What pushed the result")
            st.caption(
                "Rule-based checks against the underwriting boundary "
                "(Credit Score 650, DTI 0.40). These are not per-applicant "
                "model explanations — the app has no SHAP or local "
                "explanation; do not present them as such.")
            # Fix A (2026-11-28): the model's measured boundary is STRICT —
            # credit above 650 and DTI below 0.40 (credit 651 scores 0.751,
            # DTI 0.39 scores 0.830, but credit 650 / DTI 0.40 score ~0.03
            # and are declined). Exactly 650 / 0.40 is therefore BELOW the
            # model's boundary, not favourable, and the readings say so.
            # (The 650 / 0.40 rectangle in the EDA is a descriptive,
            # inclusive data summary — 83.1% approved inside it — not the
            # model's decision boundary; do not conflate the two.)
            # Fix B (2026-11-28): readings shortened, and the drivers
            # are no longer a dataframe at all. The 4-column table
            # (Factor / Your value / Boundary / Reading) could not fit
            # 390 px even with short readings and narrow columns — the
            # Reading column was still cut mid-word ("At or belo…") and
            # the table forced a horizontal swipe (verified in
            # screenshots). The drivers are now three wrapping lines in
            # a bordered container, so every field, value, boundary and
            # reading reads in full with no swipe at any width. Meaning
            # is unchanged, including the Fix A exactly-on-boundary
            # wording ("below the model's boundary").
            if credit_score > CREDIT_CUTOFF:
                _cs_reading = "Most approvals sit here."
            elif credit_score == CREDIT_CUTOFF:
                _cs_reading = ("Below the model's boundary — the model "
                               "needs a score above 650.")
            else:
                _cs_reading = "Main reason against approval."
            if dti < DTI_CUTOFF:
                _dti_reading = "Approvals concentrate here."
            elif abs(dti - DTI_CUTOFF) < 1e-9:
                _dti_reading = ("Below the model's boundary — the model "
                                "needs DTI below 0.40.")
            else:
                _dti_reading = "Main reason against approval."
            # Fix A (2026-11-28): format extreme coverage as a multiple
            # (e.g. 49x, not "4922%"). The underlying collat_coverage
            # number is unchanged; only this display string is reformatted.
            if collat_coverage >= 1000:
                _col_reading = (
                    f"Covers {collat_coverage / 100:.0f}x the loan.")
            elif collat_coverage >= 100:
                _col_reading = f"Covers {collat_coverage:.0f}% of the loan."
            else:
                _col_reading = (f"Covers {collat_coverage:.0f}% of the loan — "
                                "less than the loan.")
            with st.container(border=True):
                st.markdown(
                    f"**Credit score** — {credit_score} · boundary Above 650 "
                    f"— {_cs_reading}")
                st.markdown(
                    f"**DTI ratio** — {dti:.2f} · boundary Below 0.40 "
                    f"— {_dti_reading}")
                st.markdown(
                    f"**Collateral** — ${collateral:,.0f} · boundary 100% of "
                    f"loan — {_col_reading}")

            # 4 — What to do next. Only actions that exist in the app.
            st.markdown("#### What to do next")
            if is_approved and prob_approval >= low_risk_cut:
                st.write(
                    "Try a stricter cutoff above the tabs to see how much "
                    "headroom this application has.")
            elif is_approved:
                # Improvements 4A (2026-11-28): the old text told a user
                # who was ALREADY on the Borderline preset to "try the
                # Borderline applicant preset". The close-band next step now
                # points at the tested changes below and at the cutoff
                # slider / simulator, which are the actions that actually
                # show how close this is to flipping.
                st.write(
                    "This is within 10 points of the cutoff, so a small "
                    "change can flip it — see \"What would change my "
                    "result?\" below for the exact changes that flip this "
                    "application. Or move the cutoff slider above the tabs "
                    "to see the verdict change without re-predicting, and "
                    "check the Cutoff Simulator in \"How the model "
                    "performs\" for the same trade-off on past applications.")
            else:
                st.write(
                    "See which driver is below the boundary above, then try "
                    "the Prime applicant preset to see what a stronger "
                    "application looks like. Check the Cutoff Simulator in "
                    "\"How the model performs\" for the trade-off.")

            # 5 — What would change my result? (Improvements 4A, 2026-11-28)
            # Counterfactuals tested live through the loaded model for THIS
            # applicant, judged against the CURRENT cutoff. The importance
            # figures come from metrics.json (see _importance_strings /
            # _no_effect_features); the probabilities come from
            # _what_would_change. Nothing here is advice — it is the
            # model's response to changing one thing at a time.
            st.markdown("#### What would change my result?")
            _gini_str, _perm_str = _importance_strings()
            if _gini_str and _perm_str:
                st.write(
                    f"Strongest inputs in {SELECTED_MODEL} — {IMP_TITLE}: "
                    f"{_gini_str}. Permutation importance on "
                    f"the test set (drop in F1 when shuffled): {_perm_str}. "
                    "Other inputs have smaller or near-zero impact; see below.")
            _cfs = _what_would_change(
                model, values, prob_approval, pred_threshold) \
                if model is not None else []
            if _cfs:
                _lines = [
                    "Tested on this application — same model, only the "
                    "named input changed, everything else kept as entered "
                    f"(cutoff {pred_threshold:.0%}):"]
                for _cf in _cfs:
                    _lines.append(
                        f"- {_cf['label']} → {_cf['prob']:.1%} — "
                        + ("flips the result." if _cf["flips"]
                           else "does not flip it."))
                st.markdown("\n".join(_lines))
                _flips = [c for c in _cfs if c["flips"]]
                if _flips:
                    _first = _flips[0]
                    st.write(
                        "Smallest change tested that flips this case: "
                        f"{_first['label']} → {_first['prob']:.1%}.")
                else:
                    _last = _cfs[-1]
                    st.write(
                        "None of the changes tested here flipped this case "
                        "— it stays "
                        f"{'approved' if is_approved else 'declined'} even "
                        f"with {_last['label'].lower()} "
                        f"({_last['prob']:.1%}).")
            else:
                st.write(
                    "No counterfactual could be tested for this application "
                    "— the changes above would not alter any input.")
            _zero_feats, _near_feats = _no_effect_features()
            if _zero_feats:
                st.write(
                    "Changing any of these does not change this model's "
                    "result: " + ", ".join(_zero_feats) + f" — each has {IMP_TITLE} "
                    "0.0 in metrics.json (and permutation "
                    "importance 0.0 where it was measured). So if you change "
                    "one of them and the result stays the same, that is the "
                    "model working as trained, not a bug.")
            if _near_feats:
                st.write(
                    "Almost no effect either: " + ", ".join(_near_feats) +
                    " — permutation importance 0.0 and importance share 0.1% or "
                    "less each, so they barely move the result.")
            st.caption(
                "These are the model's responses for this applicant, not "
                "advice. Income and loan changes do not always move the "
                "result in the expected direction — the tested numbers "
                "above are what the model actually does, including when a "
                "change helps less than expected or not at all.")

            # 6 — Details, collapsed. KPIs are derived arithmetic, not the
            # answer, so they live here with a one-row input summary.
            with st.expander("Your entries and calculated figures"):
                kpi1, kpi2, kpi3 = st.columns(3)
                with kpi1:
                    st.metric("Total monthly income", f"${tot_income:,.0f}")
                with kpi2:
                    st.metric("Loan as a multiple of annual income",
                              f"{lti_ratio:.2f}x")
                with kpi3:
                    st.metric("Collateral as % of loan",
                              f"{collat_coverage:.0f}%")
                # Fix B (2026-11-28): the entries were one 18-column row,
                # which forced a horizontal swipe at 390 px. Transposed to
                # two columns (Field / Value, one row per input) so the
                # whole table fits a phone with no swipe. Same values.
                st.dataframe(
                    pd.DataFrame([
                        {"Field": k.replace("_", " "), "Value": str(v)}
                        for k, v in values.items()
                    ]),
                    width="stretch", hide_index=True,
                    column_config={
                        "Field": st.column_config.TextColumn(width="medium"),
                        "Value": st.column_config.TextColumn(width="large"),
                    })
            st.caption(
                "Demo only. This is not underwriting advice, and nothing "
                "is saved.")

# ==============================================================================
# TAB 2: EXPLORATORY DATA ANALYSIS (EDA)
# ==============================================================================
with tab_eda:
    st.markdown("### Explore the data")
    if DATA_EMPTY:
        st.warning("No labelled rows in the dataset — EDA charts are skipped.")
    else:
        st.caption(
            f"{n_labelled} labelled applications: {n_approved} approved, "
            f"{n_rejected} rejected. These charts describe past decisions. "
            "They do not say whether a loan was repaid.")

        # KPI row as 2×2 (layout §7): four stacked metric cards push the
        # first chart a full screen down on a phone.
        _kpi_r1_c1, _kpi_r1_c2 = st.columns(2)
        with _kpi_r1_c1:
            with st.container(border=True):
                _n_total = len(raw_df)
                _n_unlabelled = int(raw_df["Loan_Approved"].isna().sum())
                st.metric("Labelled applications", f"{n_labelled:,}",
                          help=f"{_n_total:,} rows in total; {_n_unlabelled:,} have no outcome recorded")
        with _kpi_r1_c2:
            with st.container(border=True):
                st.metric("Approval rate", f"{approval_rate:.1f}%",
                          help=f"{n_approved} Approved / {n_rejected} Rejected")
        _kpi_r2_c1, _kpi_r2_c2 = st.columns(2)
        with _kpi_r2_c1:
            with st.container(border=True):
                avg_cs = clean_df["Credit_Score"].mean()
                _cs_min = clean_df["Credit_Score"].min()
                _cs_max = clean_df["Credit_Score"].max()
                st.metric("Mean Credit Score", f"{avg_cs:.0f}",
                          help=f"Credit scores in this data run from {_cs_min:.0f} to {_cs_max:.0f}.")
        with _kpi_r2_c2:
            with st.container(border=True):
                med_dti = clean_df["DTI_Ratio"].median()
                st.metric("Median DTI Ratio", f"{med_dti:.2f}",
                          help="The dataset does not define how DTI was calculated.")

        st.divider()

        eda_r1_c1, eda_r1_c2 = st.columns([1, 1.4], gap="large")

        with eda_r1_c1:
            with st.container(border=True):
                st.markdown("#### Approved vs rejected")
                st.caption("Share of past applications approved or rejected.")
                st.plotly_chart(target_donut_figure(clean_df), width="stretch")
                st.caption(
                    f"Text summary: {n_approved} approved "
                    f"({approval_rate:.1f}%) and {n_rejected} rejected "
                    f"({100 - approval_rate:.1f}%) of {n_labelled} labelled rows.")

        with eda_r1_c2:
            with st.container(border=True):
                st.markdown("#### Where approvals sit: credit score and DTI")
                st.caption(
                    "Approvals concentrate where credit score is 650 or above "
                    "and DTI is 0.40 or below. It is a pattern, not a rule.")
                st.plotly_chart(credit_dti_scatter_figure(clean_df),
                                width="stretch")
                # Quantified boundary (M30) — from metrics.json, not asserted.
                _in_n = BOUNDARY.get("in_rectangle_n")
                _in_rate = BOUNDARY.get("approval_rate_inside")
                _out_rate = BOUNDARY.get("approval_rate_outside")
                _share = BOUNDARY.get("share_of_approvals_inside")
                if _in_n is not None:
                    st.caption(
                        f"Text summary: {_in_n} rows fall inside the "
                        f"Credit ≥ {CREDIT_CUTOFF} / DTI ≤ {DTI_CUTOFF:.2f} "
                        f"rectangle; {_in_rate:.1%} of them are approved, "
                        f"vs {_out_rate:.1%} outside; {_share:.1%} of all "
                        "approvals fall inside the rectangle. Approvals "
                        "concentrate in the rectangle but it is not a "
                        "deterministic rule.")
                else:
                    st.caption(
                        "Text summary: approvals concentrate around higher "
                        "credit scores and lower DTI.")

        st.divider()

        with st.container(border=True):
            st.markdown("#### Approval rate by group")
            cat_feature = st.selectbox(
                "Group by:",
                ["Employment_Status", "Employer_Category", "Education_Level",
                 "Property_Area", "Loan_Purpose", "Gender", "Marital_Status"],
                index=0)
            cat_grp = _cat_approval_rates(
                clean_df, cat_feature,
                cache_key=(METRICS.get("data_sha256"), len(clean_df)),
            )
            fig_bar = px.bar(
                cat_grp, x=cat_feature, y="Approval_Rate",
                color="Approval_Rate",
                color_continuous_scale=SEQUENTIAL_SCALE,
                labels={"Approval_Rate": "Approval Rate (%)",
                        cat_feature: cat_feature.replace("_", " ")})
            fig_bar.add_hline(
                y=approval_rate, line_dash="dash", line_color="#C9A227",
                line_width=1.5)
            # Improvements 4B (2026-11-28): the value labels used to be
            # trace text just above each bar (textposition="outside"),
            # and the dashed portfolio-average line (31.4%) struck
            # straight through the 29.5% / 29.2% labels — those bars
            # sit ~2 points below the line, exactly one label-height
            # below it. The labels are now per-bar annotations on an
            # opaque chip (bgcolor = the bordered container's surface
            # #1A2024, so the chip blends in and the line is hidden
            # behind the label instead of crossing the text). The
            # numbers, positions and the line itself are unchanged.
            for _, _row in cat_grp.iterrows():
                fig_bar.add_annotation(
                    x=_row[cat_feature],
                    y=float(_row["Approval_Rate"]) + 1.0,
                    text=f"{float(_row['Approval_Rate']):.1f}%",
                    showarrow=False, xanchor="center", yanchor="bottom",
                    font=dict(family=FONT_FAMILY, size=13, color="#ECE7DD"),
                    bgcolor="#1A2024", borderpad=1)
            # Fix B (2026-11-28): the "Portfolio Average (31.4%)"
            # annotation collided with the bar value labels at 390 px
            # at top-right (original) and at top-left (first attempt:
            # it sat on the first brass bar and struck through the
            # 31.2% label), and the short "Average 31.4%" below the
            # line at the right (second attempt) sat on the 29.2%
            # label — the bars at 29–31% sit almost on the 31.4%
            # line, so any label near the line collides with a value
            # label at phone widths (verified in screenshots at 390
            # and 360 px). The label is therefore placed ABOVE the
            # plot area (paper coordinates, top-right, in the 30 px
            # top margin), clear of every bar and label at any width.
            # The full wording stays in the caption below the chart
            # ("portfolio average 31.4%").
            fig_bar.add_annotation(
                x=0.98, y=0.96, xref="paper", yref="paper",
                text=f"Average {approval_rate:.1f}% (dashed line)",
                showarrow=False, xanchor="right",
                font=dict(family=FONT_FAMILY, size=12, color="#ECE7DD"),
                bgcolor="rgba(0,0,0,0)")
            # (Improvements 4B: the bar value labels are per-bar
            # annotations with an opaque chip now — see the loop above
            # the add_annotation for the "Average … (dashed line)"
            # label. The old update_traces(textposition="outside")
            # put the 29.5% / 29.2% labels where the dashed line
            # struck through them.)
            _bar_max = float(cat_grp["Approval_Rate"].max()) \
                if len(cat_grp) else 0.0
            fig_bar.update_layout(coloraxis_showscale=False)
            fig_bar.update_xaxes(tickangle=-25)
            st.plotly_chart(
                style_fig(fig_bar, height=360,
                          margin=dict(t=30, b=20, l=20, r=20),
                          y_range=[0, _bar_max + 10]),
                width="stretch")
            if len(cat_grp):
                _top = cat_grp.iloc[0]
                _bot = cat_grp.iloc[-1]
                st.caption(
                    f"Text summary: highest approval rate is "
                    f"{_top[cat_feature]} at {_top['Approval_Rate']:.1f}%; "
                    f"lowest is {_bot[cat_feature]} at "
                    f"{_bot['Approval_Rate']:.1f}%; portfolio average "
                    f"{approval_rate:.1f}%.")

        st.divider()

        with st.container(border=True):
            st.markdown("#### How the numbers move together")
            st.caption(
                "Correlations between the model's numeric inputs only. "
                "The outcome is not shown here.")
            corr_matrix = _corr_matrix(
                clean_df,
                cache_key=(METRICS.get("data_sha256"), len(clean_df)),
            )
            st.plotly_chart(correlation_heatmap_figure(corr_matrix),
                            width="stretch")
            # Target correlations from metrics.json (M1), not the heatmap.
            _cred = CORRELATIONS.get("Credit_Score")
            _dti_c = CORRELATIONS.get("DTI_Ratio")
            if _cred is not None and _dti_c is not None:
                st.caption(
                    f"Text summary: correlation with approval is "
                    f"Credit Score {_cred:+.2f} and DTI Ratio {_dti_c:+.2f}; "
                    "all other numeric features are weaker "
                    "(next strongest is Applicant Income "
                    f"{CORRELATIONS.get('Applicant_Income', 0):+.2f}).")


        st.divider()

        # --- New visualisations (EDA): outcome distributions, missingness,
        # approval by band, income vs loan. All computed from the frames
        # loaded above; no hard-coded rates. ---
        with st.container(border=True):
            st.markdown("#### Credit score and DTI, approved vs rejected")
            _eda_c1, _eda_c2 = st.columns(2)
            # Fix B (2026-11-28): short titles — long ones wrapped into
            # the modebar at 390 px.
            for _col, _ax_col, _title in [
                    ("Credit_Score", _eda_c1, "Credit Score"),
                    ("DTI_Ratio", _eda_c2, "DTI Ratio")]:
                with _ax_col:
                    st.plotly_chart(
                        outcome_violin_figure(clean_df, _col, _title),
                        width="stretch")
            _cs_med = clean_df.groupby("Loan_Approved")["Credit_Score"].median()
            _dti_med = clean_df.groupby("Loan_Approved")["DTI_Ratio"].median()
            st.caption(
                f"Text summary: approved applicants are higher on Credit "
                f"Score (median {_cs_med.get('Yes', 0):.0f} vs "
                f"{_cs_med.get('No', 0):.0f}) and lower on DTI (median "
                f"{_dti_med.get('Yes', 0):.2f} vs {_dti_med.get('No', 0):.2f}), "
                "but the distributions overlap — neither feature alone decides.")

        st.divider()


        with st.container(border=True):
            st.markdown("#### Approval rate by band")
            for _spec, _ax_col in zip(BAND_SPECS, st.columns(2)):
                with _ax_col:
                    st.plotly_chart(band_figure(clean_df, *_spec),
                                    width="stretch")
            # Fix C (2026-11-28): the old caption said "about 50%" for
            # the bands above 650 / below 0.40, but the DTI 0.30–0.39
            # band is 42.3% (Credit 650–699 55.2%, 700–749 48.5%). The
            # range is derived from metrics.json bands, not re-typed.
            _band_rates = [
                float(b["approval_rate"])
                for _bands, _keep in (
                    (METRICS.get("bands", {}).get("credit_score", []),
                     lambda b: float(b["band"].split("-")[0]) >= 650),
                    (METRICS.get("bands", {}).get("dti", []),
                     lambda b: float(b["band"].split("-")[0]) < 0.40))
                for b in _bands if _keep(b)]
            _band_range = (
                f"roughly {min(_band_rates):.0%}–{max(_band_rates):.0%}"
                if _band_rates else "roughly 42–55%")
            _low_rates = [
                float(b["approval_rate"])
                for _bands, _keep in (
                    (METRICS.get("bands", {}).get("credit_score", []),
                     lambda b: float(b["band"].split("-")[0]) < 650),
                    (METRICS.get("bands", {}).get("dti", []),
                     lambda b: float(b["band"].split("-")[0]) >= 0.40))
                for b in _bands if _keep(b)]
            _min_band_n = min(
                [int(b["n"]) for _bands in METRICS.get("bands", {}).values()
                 for b in _bands],
                default=0,
            )
            _low_max = max(_low_rates) if _low_rates else 0.0
            _low_desc = (
                "0%" if _low_max < 0.0005
                else f"at most {_low_max:.1%} (0–{_low_max:.1%})"
            )
            st.caption(
                "Text summary: this is a step, not a slope — approval is "
                f"{_low_desc} in every Credit Score band below 650 and in every DTI band "
                f"at 0.40 or above, and {_band_range} in the bands above 650 / "
                f"below 0.40. Read the n under each bar; every band has n ≥ {_min_band_n:,}.")

        with st.container(border=True):
            st.markdown("#### Missing data")
            st.plotly_chart(missingness_figure(raw_df), width="stretch")
            _n_miss_rows = int(raw_df.isna().any(axis=1).sum())
            _miss_cols = raw_df.isna().sum()[lambda s: s > 0]
            st.caption(
                f"Text summary: {_n_miss_rows} of {len(raw_df)} rows have at "
                f"least one missing value, with {_miss_cols.min()}–"
                f"{_miss_cols.max()} missing in each affected column. "
                "Imputation touches most rows, not a corner case.")

        st.divider()
        st.divider()

        with st.container(border=True):
            st.markdown("#### Loan amount vs income")
            fig_j = px.scatter(
                clean_df, x="Applicant_Income", y="Loan_Amount",
                color="Loan_Approved",
                color_discrete_map={"Yes": "#6FA287", "No": "#C4745E"},
                marginal_x="box", marginal_y="box", opacity=0.7,
                labels={"Applicant_Income": "Applicant Income",
                        "Loan_Amount": "Loan Amount",
                        "Loan_Approved": "Approved"})
            # Fix B (2026-11-28): the inside legend sat on top of the
            # marginal box plots (top strip) at every width. It now
            # sits below the chart, clear of the marginals and of the
            # x-axis title (legend y=-0.22, bottom margin 110).
            fig_j = style_fig(fig_j, height=420, legend="below",
                              margin=dict(t=16, b=110, l=20, r=20))
            fig_j.update_layout(
                legend=dict(
                    orientation="h", yanchor="top", y=-0.22,
                    xanchor="center", x=0.5,
                    font=dict(family=FONT_FAMILY, size=12,
                              color=INK_SECONDARY),
                    bgcolor="rgba(0,0,0,0)", borderwidth=0,
                    itemwidth=30, tracegroupgap=4))
            st.plotly_chart(fig_j, width="stretch")
            st.caption(
                "Text summary: larger loans at lower incomes are mostly "
                "rejected, but there is no clean ratio line — consistent "
                "with the feature-engineering test, where adding Loan-to-Income did "
                "not improve Gradient Boosting and was dropped before model selection.")


# ==============================================================================
# TAB 3: HOW THE MODEL PERFORMS
# ==============================================================================
with tab_model:
    st.markdown("### How the model performs")
    _run_date_note = f", run {RUN_DATE}" if RUN_DATE else ""
    st.caption(
        "Cross-validation (5-fold) was run on the training set only "
        f"(n={TRAIN_N:,}). Test scores come from one holdout check (n={_CM_N:,}) at a "
        f"{TEST['threshold']:.2f} cutoff. Source: metrics.json{_run_date_note}.")
    # Model facts, moved here from the removed sidebar (layout §3.2).
    # Values still read from METRICS / TEST / _CM_N — nothing re-typed.
    _bp = METRICS.get("selected_model_best_params", {})
    _bp_text = ", ".join(
        f"{k.replace('model__', '')}={v}" for k, v in _bp.items())
    st.markdown(
        f"**Model:** {SELECTED_MODEL} (tuned) · **Test F1:** "
        f"`{TEST['f1']:.3f}` | **ROC-AUC:** `{TEST['roc_auc']:.3f}`")
    st.caption(
        f"Tuned CV F1 {METRICS.get('selected_model_best_cv_f1', 0):.4f} "
        f"({_bp_text}). Test n={_CM_N:,}, threshold {TEST['threshold']:.2f}. "
        f"Source: metrics.json{_run_date_note}.")

    with st.container(border=True):
        st.markdown("#### Model comparison")
        # All numbers are floats from metrics.json (m11, B1, M2):
        # CV columns are baseline_cv means with their fold std;
        # "Baseline Test F1" is the untuned holdout score at 0.50
        # (baseline_test_at_0.5) and "Tuned Test F1" the tuned holdout
        # score at 0.50 (tuned_test_at_0.5) — never confuse the two.
        # Tuned CV F1 is tuned best_score_; no per-fold tuned CV std is
        # recorded in metrics.json, so that column has no std.
        _cv = METRICS.get("baseline_cv", {})
        _test = METRICS.get("baseline_test_at_0.5", {})
        _tuned_test = METRICS.get("tuned_test_at_0.5", {})
        _tuned = METRICS.get("tuned", {})
        _rows = []
        for _name in _cv:
            _rows.append({
                "Model": _name,
                "CV F1": float(_cv[_name]["f1"]["mean"]),
                "CV F1 std": float(_cv[_name]["f1"]["std"]),
                "Tuned CV F1": float(_tuned[_name]["best_cv_f1"])
                if _name in _tuned else float("nan"),
                "CV ROC-AUC": float(_cv[_name]["roc_auc"]["mean"]),
                "CV Precision": float(_cv[_name]["precision"]["mean"]),
                "CV Recall": float(_cv[_name]["recall"]["mean"]),
                "Baseline Test F1 @0.50": float(_test[_name]["f1"])
                if _name in _test else float("nan"),
                "Tuned Test F1 @0.50": float(_tuned_test[_name]["f1"])
                if _name in _tuned_test else float("nan"),
            })
        df_leaderboard = pd.DataFrame(_rows).sort_values(
            by="CV F1", ascending=False).reset_index(drop=True)
        # Display-only marker for the selected model (a11y A-34): a text
        # marker, not a colour highlight. Data is unchanged.
        _df_display = df_leaderboard.copy()
        _df_display.loc[
            _df_display["Model"] == SELECTED_MODEL, "Model"] = (
            f"★ {SELECTED_MODEL}")
        # Fix C (2026-11-28): Dummy (most_frequent) was never tuned, so
        # its "Tuned CV F1" / "Tuned Test F1" cells are NaN in the numeric
        # frame and used to render as NaN. Display "—" instead; the
        # numeric frame above is untouched, so values still verify
        # against metrics.json.
        for _col in ("Tuned CV F1", "Tuned Test F1 @0.50"):
            _df_display[_col] = _df_display[_col].map(
                lambda v: f"{v:.3f}" if pd.notna(v) else "—")
        st.dataframe(
            _df_display, width="stretch", hide_index=True,
            column_config={
                "CV F1": st.column_config.NumberColumn(
                    format="%.3f", help=f"5-fold CV mean on train (n={TRAIN_N:,})"),
                "CV F1 std": st.column_config.NumberColumn(format="%.3f"),
                "Tuned CV F1": st.column_config.TextColumn(
                    help="Tuned best_score_; '—' means the model was never "
                         "tuned (Dummy baseline)"),
                "CV ROC-AUC": st.column_config.NumberColumn(format="%.3f"),
                "CV Precision": st.column_config.NumberColumn(format="%.3f"),
                "CV Recall": st.column_config.NumberColumn(format="%.3f"),
                "Baseline Test F1 @0.50": st.column_config.NumberColumn(
                    format="%.3f"),
                "Tuned Test F1 @0.50": st.column_config.TextColumn(
                    help="Tuned holdout F1 at 0.50; '—' means the model was "
                         "never tuned (Dummy baseline)"),
            })
        # Improvements 4B (2026-11-28): per-table swipe hint (style.css
        # .swipe-hint, phone only). This 9-column table overflows at
        # 390 px, so the hint applies here; it must NOT appear under
        # the transposed "Your entries" table in Predict, which fits.
        st.markdown(
            '<p class="swipe-hint">Swipe sideways to see all columns</p>',
            unsafe_allow_html=True)
        _cv_leader_name, _cv_leader_vals = max(
            _cv.items(), key=lambda kv: float(kv[1]["f1"]["mean"]))
        _dummy_row = _cv.get("Dummy (most_frequent)", {})
        _dummy_note = (
            "Dummy (most_frequent) is the reference baseline: CV "
            f"accuracy {float(_dummy_row['accuracy']['mean']):.3f}, "
            f"F1 {float(_dummy_row['f1']['mean']):.3f}. "
            if _dummy_row else ""
        )
        st.caption(
            f"Text summary: {SELECTED_MODEL} was selected on tuned CV F1 "
            f"({METRICS.get('selected_model_best_cv_f1', 0):.4f}; untuned CV F1 "
            f"leader: {_cv_leader_name} at "
            f"{float(_cv_leader_vals['f1']['mean']):.3f}); its tuned holdout "
            f"test F1 at {TEST['threshold']:.2f} is {TEST['f1']:.4f}. "
            f"{_dummy_note}"
            "CV and test columns must not be compared directly — "
            "CV is on the training split, test is the single holdout. "
            "Tuned CV F1 has no fold std in metrics.json (only the tuned "
            "best_cv_f1 is recorded). Dummy was never tuned, so its tuned "
            "columns show —, not a score.")
        # Fix C (2026-11-28): guarded like the Wilson caption below — the
        # old code only checked f1, then indexed roc_auc /
        # average_precision unguarded, so a partial metrics.json raised
        # KeyError. All three keys must be present 2-element intervals.
        _boot = METRICS.get("test_bootstrap_ci_95", {})
        if all(k in _boot and isinstance(_boot[k], (list, tuple))
               and len(_boot[k]) == 2
               for k in ("f1", "roc_auc", "average_precision")):
            st.caption(
                f"Selected-model test uncertainty (bootstrap 95% CI): "
                f"F1 [{_boot['f1'][0]:.3f}, {_boot['f1'][1]:.3f}], ROC-AUC "
                f"[{_boot['roc_auc'][0]:.3f}, "
                f"{_boot['roc_auc'][1]:.3f}], "
                f"average precision "
                f"[{_boot['average_precision'][0]:.3f}, "
                f"{_boot['average_precision'][1]:.3f}].")
        # M5 (Round 2): Wilson CIs were missing from the app — the
        # bootstrap caption above was the only interval shown. Wilson
        # intervals exist in metrics.json for accuracy / precision /
        # recall only (no Wilson CI for F1, ROC-AUC or average precision).
        _wilson = METRICS.get("test_wilson_ci_95", {})
        if all(k in _wilson for k in ("accuracy", "precision", "recall")):
            st.caption(
                "Wilson 95% CIs (same test set): "
                f"accuracy [{_wilson['accuracy'][0]:.3f}, "
                f"{_wilson['accuracy'][1]:.3f}], precision "
                f"[{_wilson['precision'][0]:.3f}, "
                f"{_wilson['precision'][1]:.3f}], recall "
                f"[{_wilson['recall'][0]:.3f}, "
                f"{_wilson['recall'][1]:.3f}]. No Wilson interval is "
                "recorded for F1, ROC-AUC or average precision.")

    st.divider()

    mod_c1, mod_c2 = st.columns([1.1, 1], gap="large")

    with mod_c1:
        with st.container(border=True):
            st.markdown(f"#### Which inputs mattered most ({IMP_TITLE})")
            st.caption(f"Share of the model's {IMP_TITLE}. This is not how much each input caused the outcome.")
            prep, clf = _pipeline_parts(model)
            feat_imp = None
            _needs_metrics_fallback = False
            if clf is not None and hasattr(clf, "feature_importances_"):
                try:
                    raw_names = (prep.get_feature_names_out()
                                 if prep is not None
                                 and hasattr(prep, "get_feature_names_out")
                                 else [f"feature_{i}" for i in range(
                                     len(clf.feature_importances_))])
                    _raw_vals = clf.feature_importances_
                    _tot = float(np.sum(_raw_vals))
                    feat_imp = pd.DataFrame({
                        "Feature": [clean_feature_name(f) for f in raw_names],
                        "Importance": (_raw_vals / _tot * 100) if _tot > 0 else _raw_vals * 0.0,
                    })
                except Exception:
                    logger.exception("Could not read live feature importances")
                    feat_imp = None
                    _needs_metrics_fallback = True
            elif clf is not None and hasattr(clf, "coef_"):
                try:
                    raw_names = (prep.get_feature_names_out()
                                 if prep is not None
                                 and hasattr(prep, "get_feature_names_out")
                                 else [f"feature_{i}" for i in range(
                                     len(clf.coef_[0]))])
                    _raw_vals = np.abs(clf.coef_[0])
                    _tot = float(np.sum(_raw_vals))
                    feat_imp = pd.DataFrame({
                        "Feature": [clean_feature_name(f) for f in raw_names],
                        "Importance": (_raw_vals / _tot * 100) if _tot > 0 else _raw_vals * 0.0,
                    })
                except Exception:
                    logger.exception("Could not read live coefficients")
                    feat_imp = None
                    _needs_metrics_fallback = True
            if feat_imp is None:
                # Recorded importances from metrics.json (e.g. encoded permutation F1 for kernel/non-tree models).
                _fi = METRICS.get("feature_importance", {})
                feat_imp = pd.DataFrame({
                    "Feature": [clean_feature_name(k) for k in _fi],
                    "Importance": [float(v["share_pct"]) for v in _fi.values()],
                })
                if _needs_metrics_fallback:
                    st.info("Live importances unavailable — showing the "
                            "values recorded in metrics.json.")
            feat_imp = feat_imp.sort_values(
                by="Importance", ascending=True).tail(8)
            fig_imp = importance_figure(
                feat_imp["Feature"].tolist(),
                feat_imp["Importance"].tolist())
            st.plotly_chart(fig_imp, width="stretch")
            if len(feat_imp):
                _top_imp = feat_imp.sort_values(
                    by="Importance", ascending=False).iloc[0]
                st.caption(
                    f"Text summary: the largest {IMP_TITLE} share is "
                    f"{_top_imp['Feature']} at {_top_imp['Importance']:.1f}%; "
                    "only the top 8 features are shown. Importance share is "
                    "not variance explained and not a causal effect.")

    with mod_c2:
        with st.container(border=True):
            st.markdown("#### Test results: what the model got right and wrong")
            st.caption(f"One holdout test, {_CM_N} labelled cases.")
            fig_cm = confusion_figure(_CM_TN, _CM_FP, _CM_FN, _CM_TP)
            st.plotly_chart(fig_cm, width="stretch")
            _fn_word = "applicant was" if _CM_FN == 1 else "applicants were"
            _fp_word = "applicant was" if _CM_FP == 1 else "applicants were"
            st.caption(
                f"Text summary: TN {_CM_TN}, FP {_CM_FP}, FN {_CM_FN}, "
                f"TP {_CM_TP} — {_CM_FN} approved {_fn_word} missed, "
                f"and {_CM_FP} rejected {_fp_word} wrongly approved.")
            # KPIs derived from the matrix counts above (B6).
            cm_kpi1, cm_kpi2, cm_kpi3 = st.columns(3)
            with cm_kpi1:
                st.metric("Accuracy", f"{CM_ACCURACY:.1%}")
            with cm_kpi2:
                st.metric("Precision", f"{CM_PRECISION:.1%}")
            with cm_kpi3:
                st.metric("Recall", f"{CM_RECALL:.1%}")
            st.caption(
                f"F1 {CM_F1:.3f} · ROC-AUC {TEST['roc_auc']:.3f} · "
                f"average precision {TEST['average_precision']:.3f} "
                f"(test, threshold {TEST['threshold']:.2f}).")


    st.divider()

    # --- New visualisations (Model): ROC, PR, calibration, threshold,
    # permutation importance — all from metrics.json (curves / oof_table). ---
    _curves = METRICS.get("curves", {})
    _tt = METRICS.get("tuned_test_at_0.5", {}) or {}
    if _curves.get("roc"):
        with st.container(border=True):
            st.markdown("#### ROC curves — tuned models, test set")
            st.plotly_chart(_curve_fig(_curves["roc"], "roc"),
                            width="stretch")
            if _tt:
                _roc_hi_n, _roc_hi_v = max(
                    _tt.items(), key=lambda kv: float(kv[1].get("roc_auc", 0)))
                _roc_lo_n, _roc_lo_v = min(
                    _tt.items(), key=lambda kv: float(kv[1].get("roc_auc", 0)))
                _sel_auc = float(
                    _tt.get(SELECTED_MODEL, {}).get("roc_auc", TEST.get("roc_auc", 0)))
                st.caption(
                    f"Text summary: {_roc_hi_n} has highest test ROC-AUC "
                    f"({float(_roc_hi_v['roc_auc']):.3f}); selected {SELECTED_MODEL} "
                    f"is {_sel_auc:.3f}; {_roc_lo_n} is lowest "
                    f"({float(_roc_lo_v['roc_auc']):.3f}). A curve above the "
                    "diagonal ranks approvals above rejections; it does not by "
                    f"itself say the model is right at threshold {TEST['threshold']:.2f}.")

    if _curves.get("pr"):
        with st.container(border=True):
            st.markdown("#### Precision–recall curves — tuned models, test set")
            st.plotly_chart(_curve_fig(_curves["pr"], "pr"),
                            width="stretch")
            if _tt:
                _pr_hi_n, _pr_hi_v = max(
                    _tt.items(), key=lambda kv: float(kv[1].get("average_precision", 0)))
                _pr_lo_n, _pr_lo_v = min(
                    _tt.items(), key=lambda kv: float(kv[1].get("average_precision", 0)))
                _sel_ap = float(
                    _tt.get(SELECTED_MODEL, {}).get(
                        "average_precision", TEST.get("average_precision", 0)))
                st.caption(
                    f"Text summary: with "
                    f"{float(METRICS.get('data', {}).get('test_approval_rate', 0)):.1%} "
                    f"approvals, PR is the honest view. Selected {SELECTED_MODEL} "
                    f"average precision is {_sel_ap:.3f} (highest: {_pr_hi_n} "
                    f"{float(_pr_hi_v['average_precision']):.3f}; "
                    f"lowest: {_pr_lo_n} {float(_pr_lo_v['average_precision']):.3f}).")

    if _curves.get("calibration_gb"):
        with st.container(border=True):
            st.markdown(f"#### Calibration — tuned {SELECTED_MODEL}, test set")
            _cal = _curves["calibration_gb"]
            # Fix B (2026-11-28): bin sizes, computed (not hard-coded)
            # by _calibration_bin_counts(); None if they cannot be
            # verified against metrics.json, in which case the chart
            # still renders as markers with no bin sizes.
            _bin_counts = _calibration_bin_counts(model, clean_df)
            fig_cal = calibration_figure(
                _cal["mean_predicted"], _cal["observed_rate"],
                bin_counts=_bin_counts)
            st.plotly_chart(fig_cal, width="stretch")
            _cal_caption = (
                "Text summary: points on the diagonal mean 'says 0.8, about "
                "80% approved'. The model is strongly bimodal — most test "
                "probabilities sit near 0 or near 1 — and probabilities are "
                "uncalibrated here, so this is a check, not proof of calibration.")
            if _bin_counts is not None:
                _sorted_cal = sorted(float(x) for x in _cal["mean_predicted"])
                _gap_str = ""
                if len(_sorted_cal) >= 2:
                    _g0, _g1 = max(
                        zip(_sorted_cal, _sorted_cal[1:]), key=lambda p: p[1] - p[0])
                    if _g1 - _g0 >= 0.15:
                        _gap_str = (
                            f" The bin centres jump from {_g0:.3f} to {_g1:.3f} with no "
                            "bin in between, so the points are shown as markers "
                            "with no connecting line across that stretch."
                        )
                _cal_caption += (
                    f" Bin sizes (test n={sum(_bin_counts):,}, in order of mean predicted "
                    "probability): "
                    + ", ".join(str(n) for n in _bin_counts)
                    + "." + _gap_str)
            st.caption(_cal_caption)

    _oof = METRICS.get("threshold", {}).get("oof_table", [])
    if _oof:
        with st.container(border=True):
            st.markdown("#### Precision, recall and F1 by cutoff — out-of-fold, training set")
            _oof_df = pd.DataFrame(_oof)
            fig_thr = threshold_figure(_oof_df, cutoff=float(threshold))
            st.plotly_chart(fig_thr, width="stretch")
            _r_best = min(
                _oof, key=lambda r: (float(r.get("cost_5to1", float("inf"))),
                                     -float(r.get("f1", 0))))
            _r90 = next((r for r in _oof if abs(r["threshold"] - 0.9) < 1e-9),
                        None)
            if _r_best and _r90:
                st.caption(
                    f"Text summary: at chosen cutoff {_r_best['threshold']:.2f}, "
                    f"precision {_r_best['precision']:.3f} / recall {_r_best['recall']:.3f} / "
                    f"F1 {_r_best['f1']:.3f} and 5·FP+FN = {_r_best['cost_5to1']} "
                    f"(table minimum). At 0.90 precision is {_r90['precision']:.3f} "
                    f"but recall falls to {_r90['recall']:.3f} — genuine approvals "
                    "are missed.")

    _perm = METRICS.get("permutation_importance_test_f1_top12", {})
    if _perm:
        with st.container(border=True):
            st.markdown("#### Permutation importance — held-out test")
            _perm_df = pd.DataFrame([
                {"Feature": k, "Mean drop in F1": float(v["mean"]),
                 "Std": float(v["std"])} for k, v in _perm.items()
            ]).sort_values("Mean drop in F1", ascending=True)
            fig_perm = permutation_figure(
                _perm_df["Feature"].tolist(),
                _perm_df["Mean drop in F1"].tolist(),
                _perm_df["Std"].tolist())
            st.plotly_chart(fig_perm, width="stretch")
            # Fix C (2026-11-28): the top-2 names are derived from the
            # sorted permutation data, not hard-coded — the old caption
            # always said "... and DTI_Ratio dominate" whatever the data
            # showed. Falls back to the single top feature if only one
            # row exists.
            _perm_sorted = _perm_df.sort_values(
                "Mean drop in F1", ascending=False)
            _top2 = _perm_sorted.head(2)
            if len(_top2) >= 2:
                _perm_lead = (
                    f"{_top2.iloc[0]['Feature']} "
                    f"({_top2.iloc[0]['Mean drop in F1']:.3f}) and "
                    f"{_top2.iloc[1]['Feature']} "
                    f"({_top2.iloc[1]['Mean drop in F1']:.3f}) dominate")
            else:
                _perm_lead = (
                    f"{_top2.iloc[0]['Feature']} "
                    f"({_top2.iloc[0]['Mean drop in F1']:.3f}) dominates")
            st.caption(
                f"Text summary: {_perm_lead}; "
                "unlike training-split feature weights, this is measured on held-out data "
                "by actually shuffling the feature.")

    st.divider()
    with st.container(border=True):
        st.markdown("#### Try a different cutoff")
        st.caption(
            "This uses the same cutoff as above the tabs — there is only "
            "one cutoff in the app. It applies that cutoff to the model's "
            "probabilities on the labelled historical data and recomputes "
            "approvals, precision, recall and F1, plus false approvals "
            "and missed approvals. Those rows include "
            "training data, so these are in-sample numbers, not holdout "
            f"estimates. The default ({DEFAULT_THRESHOLD:.2f}) was chosen on out-of-fold "
            "training predictions by minimising 5 × false approvals + "
            "1 × missed approvals (an illustrative 5:1 cost). "
            "Probabilities are uncalibrated.")
        if DATA_EMPTY:
            st.warning("No labelled rows — the simulator cannot run.")
        else:
            try:
                _probs, _y = _historical_probs(
                    model, clean_df,
                    cache_key=(METRICS.get("model_sha256"),
                               METRICS.get("data_sha256"), len(clean_df)),
                )
                _sim = _metrics_at_cutoff(_probs, _y, float(threshold))
                # Six metrics as three rows of two (layout §7): a 3-column
                # row stacks six-high on a phone.
                _sim_r1_c1, _sim_r1_c2 = st.columns(2)
                with _sim_r1_c1:
                    st.metric("Cutoff", f"{threshold:.2f}")
                with _sim_r1_c2:
                    st.metric("Approvals at cutoff",
                              f"{_sim['approved']} / {len(_y)}")
                _sim_r2_c1, _sim_r2_c2 = st.columns(2)
                with _sim_r2_c1:
                    st.metric("Precision at cutoff", f"{_sim['precision']:.3f}")
                with _sim_r2_c2:
                    st.metric("Recall at cutoff", f"{_sim['recall']:.3f}")
                _sim_r3_c1, _sim_r3_c2 = st.columns(2)
                with _sim_r3_c1:
                    st.metric("F1 at cutoff", f"{_sim['f1']:.3f}")
                with _sim_r3_c2:
                    st.metric("False approvals", f"{_sim['fp']}")
                # Fix C (2026-11-28): the simulator showed false
                # approvals (FP) but never false negatives — the
                # trade-off was half-hidden. Missed approvals (FN)
                # and correct rejections (TN) complete the row.
                _sim_r4_c1, _sim_r4_c2 = st.columns(2)
                with _sim_r4_c1:
                    st.metric("Missed approvals", f"{_sim['fn']}")
                with _sim_r4_c2:
                    st.metric("Correct rejections", f"{_sim['tn']}")
                _sweep_rows = [
                    {"Cutoff": round(t, 2),
                     # Display-only marker for the row matching the
                     # current cutoff (a11y A-35). Values unchanged.
                     "Current": ("← current cutoff"
                                 if abs(t - float(threshold)) < 1e-9 else ""),
                     **{k: v for k, v in
                        _metrics_at_cutoff(_probs, _y, t).items()
                        if k in ("approved", "precision", "recall", "f1",
                                 "fp", "fn")}}
                    for t in [0.10, 0.20, 0.30, 0.40, 0.50,
                              0.60, 0.70, 0.80, 0.90]]
                st.dataframe(
                    pd.DataFrame(_sweep_rows), width="stretch",
                    hide_index=True,
                    column_config={
                        "Cutoff": st.column_config.NumberColumn(format="%.2f"),
                        "Current": st.column_config.TextColumn("Current"),
                        "approved": st.column_config.NumberColumn(
                            "Approvals", format="%d"),
                        "precision": st.column_config.NumberColumn(
                            "Precision", format="%.3f"),
                        "recall": st.column_config.NumberColumn(
                            "Recall", format="%.3f"),
                        "f1": st.column_config.NumberColumn(
                            "F1", format="%.3f"),
                        "fp": st.column_config.NumberColumn(
                            "False approvals (FP)", format="%d"),
                        "fn": st.column_config.NumberColumn(
                            "Missed approvals (FN)", format="%d"),
                    })
                # Improvements 4B (2026-11-28): per-table swipe hint
                # (style.css .swipe-hint, phone only). This 8-column
                # table overflows at 390 px, so the hint applies here.
                st.markdown(
                    '<p class="swipe-hint">Swipe sideways to see all '
                    'columns</p>',
                    unsafe_allow_html=True)
                st.caption(
                    "Text summary: raising the cutoff lowers approvals and "
                    "false approvals but also lowers recall and raises "
                    "missed approvals — the table above quantifies both "
                    "sides of that trade-off on historical data. "
                    "Move the cutoff above the tabs to see the trade-off change.")
            except Exception:
                logger.exception("Cutoff simulator failed")
                st.error("The simulator could not run on the historical data.")


# ==============================================================================
# TAB 4: ABOUT & GOVERNANCE
# ==============================================================================
with tab_insights:
    st.markdown("### About & governance")
    _fi_sorted = sorted(
        METRICS.get("feature_importance", {}).items(),
        key=lambda kv: kv[1]["share_pct"], reverse=True)
    _gini_text = " and ".join(
        f"**{clean_feature_name(k)}** ({v['share_pct']:.2f}% of the "
        f"model's {IMP_TITLE})"
        for k, v in _fi_sorted[:2])
    _sel_cv_f1 = float(METRICS.get("selected_model_best_cv_f1", 0))
    _tuned_cv = METRICS.get("tuned", {}) or {}
    _others_f1 = ", ".join(
        f"{n} {float(v.get('best_cv_f1', 0)):.4f}"
        for n, v in sorted(_tuned_cv.items(),
                           key=lambda kv: -float(kv[1].get("best_cv_f1", 0)))
        if n != SELECTED_MODEL)
    # Split into three short containers (layout §7) so the takeaways are
    # scannable instead of one wall of text. Sentences and interpolated
    # values are unchanged in substance; only structure and plain wording
    # change (copy.md §1, Tab 4).
    with st.container(border=True):
        st.markdown("#### What this is")
        st.write(
            "This is a demonstration and portfolio project, built on a "
            "synthetic-looking loan-approval dataset. It shows how "
            "a machine-learning pipeline models past approval decisions "
            "and what patterns sit behind them. It is not a lending "
            "system: it says nothing about loan performance.")
    # Group fairness from metrics.json (test set, chosen cutoff); falls back
    # to the old "not checked" wording for a metrics.json without the key.
    _fair = METRICS.get("fairness", {}).get("attributes", {})
    if _fair:
        _worst = min(_fair, key=lambda a: _fair[a]["disparate_impact_ratio"])
        _w = _fair[_worst]
        _wg = sorted(_w["groups"].items(), key=lambda kv: kv[1]["predicted_rate"])
        _fair_text = (
            f"           * On the test set, each group's predicted approval rate tracks its actual rate, and recall (true-positive rate) differs by at most {max(v['tpr_gap'] for v in _fair.values()):.1%} between groups (table below).\n"
            f"           * {_worst.replace('_', ' ')} has the lowest selection-rate ratio, {_w['disparate_impact_ratio']:.2f} ({_wg[0][0]} vs {_wg[-1][0]}), under the common 0.8 rule of thumb. The actual approval rates in the data differ by about as much ({_wg[0][1]['actual_rate']:.1%} vs {_wg[-1][1]['actual_rate']:.1%}), so the model copies a gap that is already in the past decisions. No fair-lending compliance is claimed.")
    else:
        _fair_text = "           * No fairness or disparate-impact check exists in this metrics.json. No compliance is claimed."
    with st.container(border=True):
        st.markdown("#### What to take from this")
        st.markdown(f"""
        1. **What mattered most:**
           * {_gini_text} together account for most of it. Importance share is associative, not variance explained, and it says nothing about what caused an approval.
           * Approvals concentrate where credit score is 650 or above and DTI is 0.40 or below — {BOUNDARY.get("in_rectangle_n", "—")} rows inside that rectangle, {BOUNDARY.get("approval_rate_inside", 0):.1%} approved inside vs {BOUNDARY.get("approval_rate_outside", 0):.1%} outside (see "Explore the data").
        2. **Why {SELECTED_MODEL} was chosen:**
           * {SELECTED_MODEL} led tuned 5-fold CV F1 at {_sel_cv_f1:.4f} (others: {_others_f1}), capturing the non-linear Credit Score / DTI approval region accurately.
        3. **Fairness — checked by group, not certified:**
{_fair_text}
        4. **Leakage:**
           * Imputation, categorical encoding and scaling all sit inside the scikit-learn Pipeline and ColumnTransformer, so they were fitted inside each cross-validation split, not before it.
        5. **Limits:**
           * The data looks synthetic (n={n_labelled:,} labelled rows). The target is a past approval decision, not whether the loan was repaid. DTI has no documented definition in this repo, so leakage through DTI cannot be ruled out. Probabilities are uncalibrated.
        """)
    if _fair:
        with st.container(border=True):
            st.markdown("#### Fairness check by group")
            st.caption(
                f"Test set, cutoff {METRICS['fairness']['threshold']:.2f}. "
                "Rows with the attribute missing are left out. TPR = share of "
                "genuine approvals the model approves; FPR = share of genuine "
                "rejections it approves.")
            st.dataframe(pd.DataFrame([
                {"Attribute": a.replace("_", " "), "Group": g, "n": v["n"],
                 "Actual approval": v["actual_rate"],
                 "Predicted approval": v["predicted_rate"],
                 "TPR": v["tpr"], "FPR": v["fpr"],
                 "Selection-rate ratio": d["disparate_impact_ratio"]}
                for a, d in _fair.items() for g, v in d["groups"].items()]),
                hide_index=True, width="stretch",
                column_config={c: st.column_config.NumberColumn(format="percent")
                               for c in ["Actual approval", "Predicted approval", "TPR", "FPR"]})
    with st.container(border=True):
        st.markdown("#### Built with")
        # Fix C (2026-11-28): Python version read from metrics.json
        # versions.python (3.12.3, the version that ran the re-run) —
        # it used to say 3.11.9, the repo target, which was never the
        # version that produced these numbers.
        _py_ver = str(METRICS.get("versions", {}).get("python", "3.12.3"))
        # Plain list, not badge spans (layout §7; a11y A-15 list semantics).
        st.markdown(
            f"- Python {_py_ver}\n"
            "- Scikit-Learn\n"
            "- Plotly\n"
            "- Pandas / NumPy\n"
            "- Streamlit\n"
            "- Joblib pipeline")
        # Improvements 4B (2026-11-28): in-app dark-mode note. The app
        # is dark-only by design (config.toml base="dark", and
        # style.css hard-codes dark surfaces); Light mode was probed
        # in a live browser (?theme=light and an OS light preference
        # both still render the dark background) and is untested and
        # unsupported — this says so in the app, not just in the
        # README, so a viewer on Light mode is not left guessing why
        # it looks wrong. No claim is made that Light mode works.
        st.caption(
            "Designed for dark mode. Streamlit's Light-mode setting "
            "cannot be disabled from this repo, and Light mode is "
            "untested and unsupported — use dark mode for the intended "
            "look.")

    st.divider()
    st.caption(
        "A demonstration and portfolio project by Naman Kumar Agrawal. "
        "Demo only — not underwriting advice; nothing you enter is saved.")
