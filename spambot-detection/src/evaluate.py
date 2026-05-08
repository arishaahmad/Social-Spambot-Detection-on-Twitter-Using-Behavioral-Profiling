"""
Evaluation utilities: per-class metrics, confusion matrices, multi-seed CIs,
feature-importance plots.

Pure functions on numpy arrays / pandas frames. Plotting goes through
matplotlib + seaborn with a headless backend, so callers can run this
inside scripts with no display.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.metrics import classification_report, confusion_matrix

from . import CLASS_LABELS

sns.set_theme(style="whitegrid")


# ---------------------------------------------------------------------------
# Per-class metrics
# ---------------------------------------------------------------------------

def per_class_metrics(y_true, y_pred) -> pd.DataFrame:
    """Return a tidy frame with one row per class plus macro/weighted averages.

    Columns: class, precision, recall, f1, support.
    """
    report = classification_report(
        y_true,
        y_pred,
        labels=CLASS_LABELS,
        target_names=CLASS_LABELS,
        output_dict=True,
        zero_division=0,
    )
    rows = []
    for label in CLASS_LABELS + ["macro avg", "weighted avg"]:
        block = report[label]
        rows.append(
            {
                "class": label,
                "precision": block["precision"],
                "recall": block["recall"],
                "f1": block["f1-score"],
                "support": block["support"],
            }
        )
    return pd.DataFrame(rows)


def macro_f1(y_true, y_pred) -> float:
    """Headline scalar for hypothesis checks."""
    return per_class_metrics(y_true, y_pred).query("`class` == 'macro avg'")["f1"].iloc[0]


# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------

def confusion_matrix_plot(
    y_true,
    y_pred,
    title: str,
    save_path: Path,
    normalize: bool = True,
) -> np.ndarray:
    """Annotated heatmap saved to disk; the raw matrix is returned for tables."""
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_LABELS)
    if normalize:
        with np.errstate(divide="ignore", invalid="ignore"):
            cm_display = cm / cm.sum(axis=1, keepdims=True)
            cm_display = np.nan_to_num(cm_display)
        fmt = ".2f"
    else:
        cm_display = cm
        fmt = "d"

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm_display,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=CLASS_LABELS,
        yticklabels=CLASS_LABELS,
        cbar=True,
        ax=ax,
        vmin=0,
        vmax=1 if normalize else None,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return cm


# ---------------------------------------------------------------------------
# Multi-seed aggregation
# ---------------------------------------------------------------------------

def aggregate_seeds(metrics_long: pd.DataFrame) -> pd.DataFrame:
    """Mean and 95% CI half-width per (model, metric, class).

    Uses the t-distribution with df = n - 1, which is appropriate for the
    typical 5-seed run.
    """
    def _summarise(group: pd.DataFrame) -> pd.Series:
        values = group["value"].to_numpy()
        n = len(values)
        mean = float(np.mean(values))
        if n < 2:
            return pd.Series({"mean": mean, "ci95": 0.0, "n": n})
        std = float(np.std(values, ddof=1))
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        ci95 = t_crit * std / np.sqrt(n)
        return pd.Series({"mean": mean, "ci95": ci95, "n": n})

    grouped = (
        metrics_long.groupby(["model", "metric", "class"], dropna=False)
        .apply(_summarise, include_groups=False)
        .reset_index()
    )
    return grouped


# ---------------------------------------------------------------------------
# Feature importance / coefficient plot
# ---------------------------------------------------------------------------

def feature_importance_plot(
    model,
    feature_names: list[str],
    save_path: Path,
    title: str = "Feature importance",
):
    """Bar chart of either RF feature_importances_ or |LR coefficients|.

    For multi-class LR with one-vs-rest, per-class coefficients are averaged
    in absolute value to give a single global importance score per feature.
    """
    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_)
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_)
        importances = np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)
    else:
        raise ValueError("Model has neither feature_importances_ nor coef_.")

    order = np.argsort(importances)[::-1]
    sorted_names = [feature_names[i] for i in order]
    sorted_values = importances[order]

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.barplot(x=sorted_values, y=sorted_names, ax=ax, color="steelblue")
    ax.set_xlabel("Importance")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
