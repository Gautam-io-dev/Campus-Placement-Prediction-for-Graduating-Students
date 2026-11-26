"""Campus-Placement Prediction for Graduating Students -- full experiment pipeline.

Author : Gautam Mishra | Roll No. 24020570012 | Problem 19
Course : Machine Learning, B.Sc. (Hons.) Computer Science, Ramanujan College, University of Delhi

Every number, table and figure reported in the paper is produced by this one script:

    python campus_placement_experiments.py --data Placement_Data_Full_Class.csv --outdir results

What it does
------------
1. Data audit (shape, missingness, class balance, IQR outliers, SHA-256 of the input file).
2. Exploratory figures: class balance + missingness, numeric distributions, training-set
   correlation matrix, PCA explained variance, pipeline diagram.
3. Placement classification (salary is NEVER an input -- it is a post-outcome variable):
   * preprocessing (median imputation -> 1st-99th percentile winsorisation -> z-scaling for
     numeric columns; most-frequent imputation -> one-hot for categorical columns) lives
     inside a scikit-learn Pipeline, so it is refit on every training fold;
   * majority-class baseline + four classical classifiers, each tuned with GridSearchCV
     (inner stratified 5-fold CV, scoring = F1);
   * 80:20 stratified hold-out with 2,000-sample bootstrap 95% CIs for accuracy, F1 and AUC;
   * nested 5-fold stratified CV (tuning inside every outer fold) reporting mean +/- sd;
   * ablation: winsorisation on/off and optional PCA (95 % variance);
   * subgroup / fairness analysis on out-of-fold predictions (gender, boards, specialisation,
     work experience, degree type).
4. Conditional salary regression on placed students: mean and median baselines, OLS and
   tuned Ridge, hold-out + 5-fold CV (mean +/- sd for MAE, RMSE, R^2).
5. Pre-declared success criteria are checked and written to success_criteria.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from sklearn.base import BaseEstimator, TransformerMixin, clone  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.dummy import DummyClassifier, DummyRegressor  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (  # noqa: E402
    GridSearchCV,
    KFold,
    StratifiedKFold,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)

SEED = 42
N_BOOT = 2000
EXPECTED_SHA256 = "f4f6ad9e13313a7edd12a71d88adfcec3e5153bf45469199c44e6d47c5de4bd3"

NUMERIC = ["ssc_p", "hsc_p", "degree_p", "etest_p", "mba_p"]
CATEGORICAL = ["gender", "ssc_b", "hsc_b", "hsc_s", "degree_t", "workex", "specialisation"]
SUBGROUP_ATTRS = ["gender", "ssc_b", "hsc_b", "specialisation", "workex", "degree_t"]

# Pre-declared success criteria (fixed before the revised experiments were run).
CRITERIA = {
    "C1_cv_f1_gain_over_baseline": 0.05,   # nested-CV mean F1 must beat baseline by >= 0.05
    "C2_cv_auc_min": 0.85,                 # nested-CV mean ROC-AUC >= 0.85
    "C3_holdout_f1_gain_ci_lower": 0.0,    # paired-bootstrap 95% CI of F1 gain must exclude 0
    "C4_cv_at_risk_recall_min": 0.60,      # recall on Not-Placed (at-risk) students >= 0.60
}

# Colours: validated categorical palette (fixed order, never cycled).
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
C_PLACED, C_NOT = "#2a78d6", "#eb6834"
MODEL_COLORS = {
    "Majority baseline": "#8a8985",
    "Logistic Regression": "#2a78d6",
    "k-NN": "#eb6834",
    "Gaussian Naive Bayes": "#1baf7a",
    "Decision Tree": "#eda100",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "legend.frameon": False,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


# --------------------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------------------
class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each column to percentiles learned on the training data only."""

    def __init__(self, lower: float = 1.0, upper: float = 99.0):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanpercentile(X, self.lower, axis=0)
        self.hi_ = np.nanpercentile(X, self.upper, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else
                          [f"x{i}" for i in range(self.n_features_in_)], dtype=object)


def make_preprocessor(numeric, categorical, winsorise=True, pca=False):
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if winsorise:
        num_steps.append(("winsor", Winsorizer(1.0, 99.0)))
    num_steps.append(("scale", StandardScaler()))
    cat_steps = [
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
    ct = ColumnTransformer([("num", Pipeline(num_steps), numeric),
                            ("cat", Pipeline(cat_steps), categorical)])
    steps = [("prep", ct)]
    if pca:
        steps.append(("pca", PCA(n_components=0.95, svd_solver="full", random_state=SEED)))
    return steps


def classifier_specs():
    """Model name -> (estimator, hyper-parameter grid)."""
    return {
        "Majority baseline": (DummyClassifier(strategy="most_frequent"), {}),
        "Logistic Regression": (
            LogisticRegression(max_iter=5000, random_state=SEED),
            {"model__C": [0.01, 0.1, 1.0, 10.0, 100.0],
             "model__class_weight": [None, "balanced"]},
        ),
        "k-NN": (
            KNeighborsClassifier(),
            {"model__n_neighbors": [3, 5, 7, 9, 11, 15],
             "model__weights": ["uniform", "distance"]},
        ),
        "Gaussian Naive Bayes": (
            GaussianNB(),
            {"model__var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3, 1e-2, 1e-1, 0.3, 1.0]},
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=SEED),
            {"model__max_depth": [2, 3, 4, 5, 6, None],
             "model__min_samples_leaf": [1, 5, 10],
             "model__class_weight": [None, "balanced"]},
        ),
    }


def tuned(estimator, grid, winsorise=True, pca=False):
    pipe = Pipeline(make_preprocessor(NUMERIC, CATEGORICAL, winsorise, pca) + [("model", estimator)])
    if not grid:
        return pipe
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    return GridSearchCV(pipe, grid, scoring="f1", cv=inner, n_jobs=-1, refit=True)


def best_params(fitted):
    if isinstance(fitted, GridSearchCV):
        return {k.replace("model__", ""): v for k, v in fitted.best_params_.items()}
    return {"strategy": "most_frequent"}


# --------------------------------------------------------------------------------------
# Metrics helpers
# --------------------------------------------------------------------------------------
def clf_metrics(y, pred, proba):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, proba) if len(np.unique(y)) == 2 else np.nan,
        "at_risk_recall": tn / (tn + fp) if (tn + fp) else np.nan,  # recall on Not Placed
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def bootstrap_ci(y, pred, proba, rng, n=N_BOOT):
    """Percentile 95% CI for accuracy, F1 and ROC-AUC on a fixed test set."""
    y, pred, proba = map(np.asarray, (y, pred, proba))
    stats = {"accuracy": [], "f1": [], "roc_auc": []}
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        stats["accuracy"].append(accuracy_score(y[idx], pred[idx]))
        stats["f1"].append(f1_score(y[idx], pred[idx], zero_division=0))
        stats["roc_auc"].append(roc_auc_score(y[idx], proba[idx]))
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in stats.items()}


def paired_bootstrap_gain(y, pred_a, pred_b, rng, n=N_BOOT):
    """CI of F1(a) - F1(b) on the same bootstrap resamples."""
    y, pred_a, pred_b = map(np.asarray, (y, pred_a, pred_b))
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        diffs.append(f1_score(y[idx], pred_a[idx], zero_division=0)
                     - f1_score(y[idx], pred_b[idx], zero_division=0))
    return float(np.mean(diffs)), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def r3(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 3)


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
def fig_audit(df, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1, 1.6]})
    counts = df["status"].value_counts().reindex(["Placed", "Not Placed"])
    bars = axes[0].bar(counts.index, counts.values, color=[C_PLACED, C_NOT], width=0.55)
    for b, v in zip(bars, counts.values):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 3, f"{v} ({v / len(df):.1%})",
                     ha="center", color=INK, fontsize=9)
    axes[0].set_ylabel("Students")
    axes[0].set_title("(a) Placement status")
    axes[0].set_ylim(0, counts.max() * 1.18)
    axes[0].grid(axis="x", visible=False)

    miss = df.isna().mean().mul(100)
    axes[1].barh(miss.index, miss.values, color=[C_NOT if v > 0 else "#b8b7b2" for v in miss.values])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Missing values (%)")
    axes[1].set_title("(b) Missingness by column")
    axes[1].set_xlim(0, 40)
    axes[1].text(miss["salary"] + 0.8, list(miss.index).index("salary"), f"{miss['salary']:.1f}%",
                 va="center", fontsize=9, color=INK)
    axes[1].grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig1_class_balance_missingness.png"))
    plt.close(fig)


def fig_distributions(df, out):
    labels = {"ssc_p": "Grade 10 % (ssc_p)", "hsc_p": "Grade 12 % (hsc_p)",
              "degree_p": "Degree % (degree_p)", "etest_p": "Employability test % (etest_p)",
              "mba_p": "MBA % (mba_p)"}
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2))
    for ax, col in zip(axes.flat, NUMERIC):
        bins = np.linspace(df[col].min(), df[col].max(), 16)
        for status, color in [("Placed", C_PLACED), ("Not Placed", C_NOT)]:
            vals = df.loc[df["status"] == status, col]
            ax.hist(vals, bins=bins, color=color, alpha=0.55, label=f"{status} (n={len(vals)})",
                    edgecolor="white", linewidth=0.8)
            ax.axvline(vals.median(), color=color, linewidth=2, linestyle="--")
        ax.set_title(labels[col], fontsize=10)
        ax.set_ylabel("Students")
        ax.grid(axis="x", visible=False)
    sal = df.loc[df["salary"].notna(), "salary"] / 1e5
    ax = axes.flat[5]
    ax.hist(sal, bins=20, color=C_PLACED, alpha=0.8, edgecolor="white")
    ax.axvline(sal.median(), color=INK, linewidth=2, linestyle="--")
    ax.set_title("Offered salary, placed only (lakh INR)", fontsize=10)
    ax.set_ylabel("Students")
    ax.grid(axis="x", visible=False)
    axes.flat[0].legend(fontsize=8, loc="upper left")
    fig.text(0.5, -0.01, "Dashed lines mark group medians.", ha="center", color=INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig2_numeric_distributions.png"))
    plt.close(fig)


def fig_correlation(train_df, out):
    d = train_df[NUMERIC].copy()
    d["placed"] = (train_df["status"] == "Placed").astype(int)
    corr = d.corr()
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    ax.grid(False)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.5,
                    color="white" if abs(v) > 0.6 else INK)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")
    ax.set_title(f"Training-set correlations (n = {len(train_df)})")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig3_correlation_train.png"))
    plt.close(fig)
    return corr


def fig_pca(train_df, out):
    z = StandardScaler().fit_transform(train_df[NUMERIC])
    p = PCA(random_state=SEED).fit(z)
    ind = p.explained_variance_ratio_ * 100
    cum = np.cumsum(ind)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    xs = np.arange(1, len(ind) + 1)
    ax.bar(xs, ind, color=C_PLACED, width=0.55, label="Individual")
    ax.plot(xs, cum, color=C_NOT, marker="o", markersize=7, linewidth=2, label="Cumulative")
    ax.axhline(95, color=INK2, linestyle=":", linewidth=1.2)
    ax.text(0.6, 96.5, "95 % threshold", fontsize=8.5, color=INK2)
    for x, c in zip(xs, cum):
        ax.text(x, c - 7, f"{c:.1f}%", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(xs, [f"PC{i}" for i in xs])
    ax.set_ylabel("Explained variance (%)")
    ax.set_ylim(0, 105)
    ax.legend(loc="center right")
    ax.set_title("PCA on standardised numeric predictors (training set)")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig4_pca_variance.png"))
    plt.close(fig)
    return {"individual_pct": [round(float(v), 2) for v in ind],
            "cumulative_pct": [round(float(v), 2) for v in cum]}


def fig_pipeline(out):
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3.6)
    ax.axis("off")

    def box(x, y, w, h, text, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=fc, ec=INK2, lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.6, color=INK)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.3))

    box(0.1, 1.4, 1.6, 0.9, "Raw CSV\n215 x 15\n(SHA-256 checked)", "#eef4fc")
    box(2.0, 1.4, 1.7, 0.9, "Drop sl_no, status,\nsalary from X\n(leakage guard)", "#fdeee7")
    box(4.0, 2.3, 1.8, 0.9, "Stratified 80:20\nhold-out (seed 42)", "#eef4fc")
    box(4.0, 0.5, 1.8, 0.9, "Outer stratified\n5-fold CV (nested)", "#eef4fc")
    box(6.1, 1.25, 2.3, 1.25,
        "Pipeline fit on training\nfold only:\nimpute -> winsorise 1-99%\n-> scale | one-hot\n(+ optional PCA 95%)",
        "#e8f7f1")
    box(8.7, 1.4, 2.2, 0.9, "GridSearchCV\n(inner stratified 5-fold,\nscoring = F1)", "#fff4dc")
    arrow(1.7, 1.85, 2.0, 1.85)
    arrow(3.7, 1.95, 4.0, 2.7)
    arrow(3.7, 1.75, 4.0, 1.0)
    arrow(5.8, 2.7, 6.1, 2.1)
    arrow(5.8, 1.0, 6.1, 1.6)
    arrow(8.4, 1.85, 8.7, 1.85)
    ax.text(9.8, 0.95, "Outputs: test metrics + bootstrap 95% CI,\nCV mean ± sd, ablation,\n"
            "subgroup audit, salary regression", ha="center", va="top", fontsize=8.3, color=INK2)
    ax.text(5.5, 3.45, "Salary is a post-outcome variable: excluded from classification, "
            "used only as the target of conditional regression on placed students",
            ha="center", fontsize=8.6, color=INK)
    fig.savefig(os.path.join(out, "fig5_pipeline.png"))
    plt.close(fig)


def fig_roc(roc_data, out):
    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    for name, (fpr, tpr, auc, ci) in roc_data.items():
        style = "--" if name == "Majority baseline" else "-"
        ax.plot(fpr, tpr, style, color=MODEL_COLORS[name], linewidth=2,
                label=f"{name}: AUC {auc:.3f} [{ci[0]:.2f}, {ci[1]:.2f}]")
    ax.plot([0, 1], [0, 1], color=GRID, linewidth=1)
    ax.set_xlabel("False-positive rate (Not Placed predicted Placed)")
    ax.set_ylabel("True-positive rate (recall on Placed)")
    ax.set_title("ROC curves, tuned models, held-out test (n = 43)")
    ax.legend(fontsize=7.8, loc="lower right", title="AUC [bootstrap 95% CI]", title_fontsize=8)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig6_roc_curves.png"))
    plt.close(fig)


def fig_cv(cv_summary, out):
    metrics = [("f1", "F1"), ("roc_auc", "ROC-AUC"), ("at_risk_recall", "Recall on Not Placed")]
    names = list(cv_summary["model"])
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, (m, label) in zip(axes, metrics):
        for i, name in enumerate(names):
            row = cv_summary[cv_summary["model"] == name].iloc[0]
            ax.errorbar(row[f"{m}_mean"], i, xerr=row[f"{m}_sd"], fmt="o", color=MODEL_COLORS[name],
                        markersize=8, capsize=4, linewidth=2)
            ax.text(row[f"{m}_mean"], i - 0.28, f"{row[f'{m}_mean']:.3f}", ha="center",
                    fontsize=8, color=INK)
        ax.set_title(label)
        ax.set_xlim(-0.05, 1.05)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(names)), names)
    axes[0].set_ylim(len(names) - 0.5, -0.9)
    fig.suptitle("Nested 5-fold CV: mean ± sd across outer folds", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig8_cv_mean_sd.png"))
    plt.close(fig)


def fig_confusions(holdout_rows, out):
    fig, axes = plt.subplots(1, len(holdout_rows), figsize=(13, 3.0))
    for ax, r in zip(axes, holdout_rows):
        cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=32)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=12,
                        color="white" if cm[i, j] > 18 else INK)
        ax.set_xticks([0, 1], ["Not Placed", "Placed"], fontsize=8)
        ax.set_yticks([0, 1], ["Not Placed", "Placed"], fontsize=8)
        ax.set_xlabel("Predicted", fontsize=8.5)
        ax.set_title(r["model"], fontsize=9)
        ax.grid(False)
    axes[0].set_ylabel("Actual", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig7_confusion_matrices.png"))
    plt.close(fig)


def fig_subgroups(sub, out):
    sub = sub.copy()
    sub["label"] = sub["attribute"] + " = " + sub["subgroup"] + "  (n=" + sub["n"].astype(str) + ", not placed=" + sub["n_not_placed"].astype(str) + ")"
    fig, ax = plt.subplots(figsize=(9.0, 5.8))
    y = np.arange(len(sub))
    ax.scatter(sub["recall_placed"], y + 0.13, color=C_PLACED, s=55, label="Recall on Placed (TPR)", zorder=3)
    ax.scatter(sub["recall_not_placed"], y - 0.13, color=C_NOT, s=55, marker="s",
               label="Recall on Not Placed (at-risk)", zorder=3)
    ax.set_yticks(y, sub["label"], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Recall (out-of-fold predictions, tuned Logistic Regression)")
    ax.legend(loc="lower left", fontsize=8.5)
    ax.set_title("Subgroup error audit")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig9_subgroup_recall.png"))
    plt.close(fig)


def fig_salary(sal_cv, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    names = list(sal_cv["model"])
    colors = ["#8a8985", "#b8b7b2", C_PLACED, "#1baf7a"]
    for ax, m, label in [(axes[0], "mae", "MAE (lakh INR)"), (axes[1], "rmse", "RMSE (lakh INR)")]:
        for i, name in enumerate(names):
            row = sal_cv.iloc[i]
            ax.errorbar(row[f"cv_{m}_mean"] / 1e5, i, xerr=row[f"cv_{m}_sd"] / 1e5, fmt="o",
                        color=colors[i], markersize=8, capsize=4, linewidth=2)
        ax.set_xlabel(label)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(names)), names)
    axes[0].invert_yaxis()
    fig.suptitle("Conditional salary regression, 5-fold CV mean ± sd (placed students, n = 148)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig10_salary_cv.png"))
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Main experiment
# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="Placement_Data_Full_Class.csv")
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()
    out = args.outdir
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(SEED)

    # ---------------- 1. Load + audit ----------------
    sha = hashlib.sha256(open(args.data, "rb").read()).hexdigest()
    if sha != EXPECTED_SHA256:
        print(f"WARNING: dataset SHA-256 {sha} differs from the version used in the paper.")
    df = pd.read_csv(args.data)
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.drop(columns=["sl_no"])
    df["status"] = df["status"].str.strip()

    q1, q3 = df[NUMERIC].quantile(0.25), df[NUMERIC].quantile(0.75)
    iqr = q3 - q1
    outliers = ((df[NUMERIC] < q1 - 1.5 * iqr) | (df[NUMERIC] > q3 + 1.5 * iqr)).sum()
    audit = {
        "sha256": sha,
        "rows": int(len(df)),
        "columns_after_dropping_id": int(df.shape[1]),
        "placed": int((df["status"] == "Placed").sum()),
        "not_placed": int((df["status"] == "Not Placed").sum()),
        "missing_by_column": {k: int(v) for k, v in df.isna().sum().items()},
        "salary_missing_only_for_not_placed": bool(
            (df["salary"].isna() == (df["status"] == "Not Placed")).all()),
        "iqr_outliers": {k: int(v) for k, v in outliers.items()},
        "numeric_ranges": {c: [float(df[c].min()), float(df[c].max())] for c in NUMERIC + ["salary"]},
    }
    json.dump(audit, open(os.path.join(out, "data_audit.json"), "w"), indent=2)

    desc = df.groupby("status")[NUMERIC].agg(["mean", "median", "std"]).T.round(2)
    desc.to_csv(os.path.join(out, "descriptive_stats_by_status.csv"))
    print("Data audit:", {k: audit[k] for k in ["rows", "placed", "not_placed"]})

    X = df[NUMERIC + CATEGORICAL]          # salary and status are never features
    y = (df["status"] == "Placed").astype(int).values

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    train_df = df.loc[X_tr.index]

    # ---------------- 2. EDA figures ----------------
    fig_audit(df, out)
    fig_distributions(df, out)
    corr = fig_correlation(train_df, out)
    corr.round(3).to_csv(os.path.join(out, "correlation_train.csv"))
    pca_info = fig_pca(train_df, out)
    json.dump(pca_info, open(os.path.join(out, "pca_variance.json"), "w"), indent=2)
    fig_pipeline(out)

    specs = classifier_specs()

    # ---------------- 3a. Hold-out with tuning + bootstrap ----------------
    print("\n== Hold-out evaluation (tuned on training split) ==")
    holdout_rows, roc_data, preds, best = [], {}, {}, {}
    for name, (est, grid) in specs.items():
        model = tuned(clone(est), grid).fit(X_tr, y_tr)
        pred = model.predict(X_te)
        proba = model.predict_proba(X_te)[:, 1]
        m = clf_metrics(y_te, pred, proba)
        ci = bootstrap_ci(y_te, pred, proba, rng)
        preds[name] = pred
        best[name] = best_params(model)
        row = {"model": name, **{k: r3(v) if isinstance(v, float) else v for k, v in m.items()}}
        for k, (lo, hi) in ci.items():
            row[f"{k}_ci_low"], row[f"{k}_ci_high"] = r3(lo), r3(hi)
        row["best_params"] = json.dumps(best[name], default=str)
        holdout_rows.append(row)
        fpr, tpr, _ = roc_curve(y_te, proba)
        roc_data[name] = (fpr, tpr, m["roc_auc"], ci["roc_auc"])
        print(f"{name:22s} F1={m['f1']:.3f} [{ci['f1'][0]:.3f},{ci['f1'][1]:.3f}] "
              f"AUC={m['roc_auc']:.3f} params={best[name]}")

    gains = {}
    for name in specs:
        if name != "Majority baseline":
            gains[name] = paired_bootstrap_gain(y_te, preds[name], preds["Majority baseline"], rng)
    for r in holdout_rows:
        g = gains.get(r["model"])
        r["f1_gain_vs_baseline"] = r3(g[0]) if g else None
        r["f1_gain_ci_low"] = r3(g[1]) if g else None
        r["f1_gain_ci_high"] = r3(g[2]) if g else None
    holdout = pd.DataFrame(holdout_rows)
    holdout.to_csv(os.path.join(out, "holdout_metrics.csv"), index=False)
    fig_roc(roc_data, out)
    fig_confusions(holdout_rows, out)

    # Logistic-regression coefficients (hold-out model, standardised scale)
    lr_est, lr_grid = specs["Logistic Regression"]
    lr_fit = tuned(clone(lr_est), lr_grid).fit(X_tr, y_tr).best_estimator_
    names_out = lr_fit.named_steps["prep"].get_feature_names_out()
    coefs = pd.DataFrame({"feature": [n.split("__", 1)[1] for n in names_out],
                          "coef": lr_fit.named_steps["model"].coef_[0]})
    coefs = coefs.reindex(coefs["coef"].abs().sort_values(ascending=False).index)
    coefs.round(4).to_csv(os.path.join(out, "lr_coefficients.csv"), index=False)

    # ---------------- 3b. Nested CV (mean +/- sd) ----------------
    print("\n== Nested 5-fold CV ==")
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_rows, oof = [], {}
    for name, (est, grid) in specs.items():
        oof_pred, oof_proba = np.zeros(len(y), int), np.zeros(len(y))
        for k, (tr, te) in enumerate(outer.split(X, y), 1):
            model = tuned(clone(est), grid).fit(X.iloc[tr], y[tr])
            p = model.predict(X.iloc[te])
            pr = model.predict_proba(X.iloc[te])[:, 1]
            oof_pred[te], oof_proba[te] = p, pr
            fold_rows.append({"model": name, "fold": k, **clf_metrics(y[te], p, pr),
                              "best_params": json.dumps(best_params(model), default=str)})
        oof[name] = (oof_pred, oof_proba)
    folds = pd.DataFrame(fold_rows)
    folds.to_csv(os.path.join(out, "cv_fold_metrics.csv"), index=False)
    metric_cols = ["accuracy", "precision", "recall", "f1", "roc_auc", "at_risk_recall"]
    cv_summary = folds.groupby("model", sort=False)[metric_cols].agg(["mean", "std"])
    cv_summary.columns = [f"{m}_{'sd' if s == 'std' else 'mean'}" for m, s in cv_summary.columns]
    cv_summary = cv_summary.reset_index().round(3)
    cv_summary.to_csv(os.path.join(out, "cv_metrics_mean_sd.csv"), index=False)
    print(cv_summary[["model", "f1_mean", "f1_sd", "roc_auc_mean", "roc_auc_sd"]].to_string(index=False))
    fig_cv(cv_summary, out)

    # ---------------- 3c. Ablation: winsorisation / PCA ----------------
    print("\n== Ablation ==")
    abl_rows = []
    for name in ["Logistic Regression", "k-NN"]:
        est, grid = specs[name]
        for label, w, p in [("winsorised (default)", True, False), ("no winsorisation", False, False),
                            ("winsorised + PCA 95%", True, True)]:
            scores = []
            for tr, te in outer.split(X, y):
                model = tuned(clone(est), grid, winsorise=w, pca=p).fit(X.iloc[tr], y[tr])
                scores.append(clf_metrics(y[te], model.predict(X.iloc[te]),
                                          model.predict_proba(X.iloc[te])[:, 1]))
            s = pd.DataFrame(scores)
            hold = tuned(clone(est), grid, winsorise=w, pca=p).fit(X_tr, y_tr)
            hm = clf_metrics(y_te, hold.predict(X_te), hold.predict_proba(X_te)[:, 1])
            abl_rows.append({"model": name, "setting": label,
                             "test_f1": r3(hm["f1"]), "test_auc": r3(hm["roc_auc"]),
                             "cv_f1_mean": r3(s["f1"].mean()), "cv_f1_sd": r3(s["f1"].std()),
                             "cv_auc_mean": r3(s["roc_auc"].mean()), "cv_auc_sd": r3(s["roc_auc"].std())})
            print(abl_rows[-1])
    pd.DataFrame(abl_rows).to_csv(os.path.join(out, "ablation_results.csv"), index=False)

    # ---------------- 3d. Subgroup / fairness audit ----------------
    lr_pred, lr_proba = oof["Logistic Regression"]
    sub_rows = []
    for attr in SUBGROUP_ATTRS:
        for g in sorted(df[attr].unique()):
            mask = (df[attr] == g).values
            yt, yp = y[mask], lr_pred[mask]
            tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
            sub_rows.append({
                "attribute": attr, "subgroup": g, "n": int(mask.sum()),
                "n_not_placed": int((yt == 0).sum()),
                "actual_placed_rate": r3(yt.mean()), "predicted_placed_rate": r3(yp.mean()),
                "accuracy": r3(accuracy_score(yt, yp)),
                "precision": r3(precision_score(yt, yp, zero_division=0)),
                "recall_placed": r3(tp / (tp + fn)) if tp + fn else None,
                "recall_not_placed": r3(tn / (tn + fp)) if tn + fp else None,
                "fpr": r3(fp / (fp + tn)) if fp + tn else None,
                "f1": r3(f1_score(yt, yp, zero_division=0)),
                "roc_auc": r3(roc_auc_score(yt, lr_proba[mask])) if len(np.unique(yt)) == 2 else None,
            })
    sub = pd.DataFrame(sub_rows)
    sub.to_csv(os.path.join(out, "subgroup_results.csv"), index=False)
    gap_rows = []
    for attr, g in sub.groupby("attribute", sort=False):
        gap_rows.append({
            "attribute": attr,
            "selection_rate_gap": r3(g["predicted_placed_rate"].max() - g["predicted_placed_rate"].min()),
            "base_rate_gap": r3(g["actual_placed_rate"].max() - g["actual_placed_rate"].min()),
            "tpr_gap": r3(g["recall_placed"].max() - g["recall_placed"].min()),
            "at_risk_recall_gap": r3(g["recall_not_placed"].max() - g["recall_not_placed"].min()),
            "accuracy_gap": r3(g["accuracy"].max() - g["accuracy"].min()),
        })
    pd.DataFrame(gap_rows).to_csv(os.path.join(out, "fairness_gaps.csv"), index=False)
    fig_subgroups(sub, out)

    # ---------------- 4. Conditional salary regression ----------------
    print("\n== Salary regression (placed only) ==")
    sal = df[(df["status"] == "Placed") & df["salary"].notna()]
    Xs, ys = sal[NUMERIC + CATEGORICAL], sal["salary"].astype(float).values
    reg_specs = {
        "Mean baseline": (DummyRegressor(strategy="mean"), {}),
        "Median baseline": (DummyRegressor(strategy="median"), {}),
        "Linear Regression (OLS)": (LinearRegression(), {}),
        "Ridge (tuned alpha)": (Ridge(), {"model__alpha": [0.1, 1, 10, 30, 100, 300, 1000, 3000, 10000]}),
    }

    def reg_model(est, grid):
        pipe = Pipeline(make_preprocessor(NUMERIC, CATEGORICAL) + [("model", est)])
        if not grid:
            return pipe
        return GridSearchCV(pipe, grid, scoring="neg_mean_absolute_error",
                            cv=KFold(5, shuffle=True, random_state=SEED), n_jobs=-1)

    Xs_tr, Xs_te, ys_tr, ys_te = train_test_split(Xs, ys, test_size=0.2, random_state=SEED)
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    sal_rows, sal_folds = [], []
    for name, (est, grid) in reg_specs.items():
        mdl = reg_model(clone(est), grid).fit(Xs_tr, ys_tr)
        p = mdl.predict(Xs_te)
        cvs = []
        for k, (tr, te) in enumerate(kf.split(Xs), 1):
            mk = reg_model(clone(est), grid).fit(Xs.iloc[tr], ys[tr])
            pk = mk.predict(Xs.iloc[te])
            cvs.append({"model": name, "fold": k, "mae": mean_absolute_error(ys[te], pk),
                        "rmse": rmse(ys[te], pk), "r2": r2_score(ys[te], pk)})
        c = pd.DataFrame(cvs)
        sal_folds.extend(cvs)
        sal_rows.append({
            "model": name, "n_train": len(ys_tr), "n_test": len(ys_te),
            "test_mae": round(mean_absolute_error(ys_te, p), 1), "test_rmse": round(rmse(ys_te, p), 1),
            "test_r2": r3(r2_score(ys_te, p)),
            "cv_mae_mean": round(c["mae"].mean(), 1), "cv_mae_sd": round(c["mae"].std(), 1),
            "cv_rmse_mean": round(c["rmse"].mean(), 1), "cv_rmse_sd": round(c["rmse"].std(), 1),
            "cv_r2_mean": r3(c["r2"].mean()), "cv_r2_sd": r3(c["r2"].std()),
            "best_params": json.dumps({k.replace("model__", ""): v for k, v in mdl.best_params_.items()})
            if isinstance(mdl, GridSearchCV) else "{}",
        })
        print(sal_rows[-1])
    sal_res = pd.DataFrame(sal_rows)
    sal_res.to_csv(os.path.join(out, "salary_results.csv"), index=False)
    pd.DataFrame(sal_folds).round(3).to_csv(os.path.join(out, "salary_cv_folds.csv"), index=False)
    fig_salary(sal_res, out)

    # ---------------- 5. Success criteria ----------------
    learned = cv_summary[cv_summary["model"] != "Majority baseline"]
    top = learned.sort_values("f1_mean", ascending=False).iloc[0]
    base = cv_summary[cv_summary["model"] == "Majority baseline"].iloc[0]
    g = gains[top["model"]]
    checks = {
        "selected_model": top["model"],
        "C1": {"rule": f"CV F1 >= baseline CV F1 + {CRITERIA['C1_cv_f1_gain_over_baseline']}",
               "value": r3(top["f1_mean"] - base["f1_mean"]),
               "pass": bool(top["f1_mean"] - base["f1_mean"] >= CRITERIA["C1_cv_f1_gain_over_baseline"])},
        "C2": {"rule": f"CV ROC-AUC >= {CRITERIA['C2_cv_auc_min']}", "value": r3(top["roc_auc_mean"]),
               "pass": bool(top["roc_auc_mean"] >= CRITERIA["C2_cv_auc_min"])},
        "C3": {"rule": "lower 95% CI of held-out F1 gain over baseline > 0", "value": r3(g[1]),
               "pass": bool(g[1] > CRITERIA["C3_holdout_f1_gain_ci_lower"])},
        "C4": {"rule": f"CV recall on Not Placed >= {CRITERIA['C4_cv_at_risk_recall_min']}",
               "value": r3(top["at_risk_recall_mean"]),
               "pass": bool(top["at_risk_recall_mean"] >= CRITERIA["C4_cv_at_risk_recall_min"])},
    }
    json.dump(checks, open(os.path.join(out, "success_criteria.json"), "w"), indent=2)
    print("\nSuccess criteria:", json.dumps(checks, indent=1))

    meta = {"seed": SEED, "n_bootstrap": N_BOOT, "python": platform.python_version(),
            "numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__, "data_sha256": sha,
            "holdout_best_params": best}
    json.dump(meta, open(os.path.join(out, "run_metadata.json"), "w"), indent=2, default=str)
    print(f"\nAll outputs written to '{out}/'")


if __name__ == "__main__":
    main()
