"""
Supervised classification (RQ1, RQ2 / H1, H2).

Three real classifiers — Logistic Regression, RBF-kernel SVM, Random Forest —
plus two baselines (majority class, single-feature decision stump on
statuses_per_day). Tuning uses stratified 5-fold CV with f1_macro scoring
and class-weighted loss; the best model on validation is refit on
train+val combined and evaluated on the held-out test set once.

The multi-seed harness re-splits, re-tunes (cheap on this data) and
re-evaluates across `EXTRA_SEEDS` to produce 95% CIs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from . import (
    ALL_FEATURES,
    CLASS_LABELS,
    CLASSIFY_DIR,
    CV_FOLDS,
    EXTRA_SEEDS,
    LR_PARAM_GRID,
    RANDOM_SEED,
    RF_PARAM_GRID,
    SCORING,
    SVM_PARAM_GRID,
)
from .evaluate import (
    confusion_matrix_plot,
    feature_importance_plot,
    macro_f1,
    per_class_metrics,
)
from .features import transform_splits
from .preprocess import make_splits


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------

def fit_majority_baseline(X_train, y_train, seed: int = RANDOM_SEED) -> DummyClassifier:
    clf = DummyClassifier(strategy="most_frequent", random_state=seed)
    clf.fit(X_train, y_train)
    return clf


def fit_threshold_baseline(
    X_train,
    y_train,
    feature: str = "statuses_per_day",
    max_depth: int = 3,
    seed: int = RANDOM_SEED,
) -> DecisionTreeClassifier:
    """Single-feature decision stump (depth-3 tree on one column).

    This is the simplest principled multi-class extension of a one-feature
    threshold rule: the tree learns up to 7 thresholds on `statuses_per_day`
    and predicts the class-weighted majority within each leaf.
    """
    clf = DecisionTreeClassifier(
        max_depth=max_depth,
        class_weight="balanced",
        random_state=seed,
    )
    clf.fit(X_train[[feature]].values, y_train)
    clf._feature = feature  # bookkeeping for predict()
    return clf


def predict_threshold_baseline(clf: DecisionTreeClassifier, X) -> np.ndarray:
    feature = getattr(clf, "_feature", "statuses_per_day")
    return clf.predict(X[[feature]].values)


# ---------------------------------------------------------------------------
# Tuned classifiers
# ---------------------------------------------------------------------------

def _grid_search(
    estimator,
    param_grid: dict,
    X_train,
    y_train,
    seed: int,
) -> GridSearchCV:
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)
    gs = GridSearchCV(
        estimator,
        param_grid,
        cv=cv,
        scoring=SCORING,
        n_jobs=-1,
        refit=True,
    )
    gs.fit(X_train, y_train)
    return gs


def tune_logistic_regression(X_train, y_train, seed: int = RANDOM_SEED) -> GridSearchCV:
    estimator = LogisticRegression(
        penalty="l2",
        class_weight="balanced",
        solver="lbfgs",
        max_iter=2000,
        random_state=seed,
    )
    return _grid_search(estimator, LR_PARAM_GRID, X_train, y_train, seed)


def tune_svm(X_train, y_train, seed: int = RANDOM_SEED) -> GridSearchCV:
    estimator = SVC(
        kernel="rbf",
        class_weight="balanced",
        random_state=seed,
    )
    return _grid_search(estimator, SVM_PARAM_GRID, X_train, y_train, seed)


def tune_random_forest(X_train, y_train, seed: int = RANDOM_SEED) -> GridSearchCV:
    estimator = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        n_jobs=-1,
        random_state=seed,
    )
    return _grid_search(estimator, RF_PARAM_GRID, X_train, y_train, seed)


# ---------------------------------------------------------------------------
# Single-seed pipeline
# ---------------------------------------------------------------------------

# (model_name, fit_fn, is_baseline, predict_fn_or_None)
ModelSpec = tuple[str, Callable, bool, Callable | None]


def _model_specs() -> list[ModelSpec]:
    return [
        ("majority", fit_majority_baseline, True, None),
        ("threshold_stump", fit_threshold_baseline, True, predict_threshold_baseline),
        ("logistic_regression", tune_logistic_regression, False, None),
        ("svm_rbf", tune_svm, False, None),
        ("random_forest", tune_random_forest, False, None),
    ]


def run_classification_phase(
    transformed: dict,
    out_dir: Path = CLASSIFY_DIR,
    seed: int = RANDOM_SEED,
) -> dict:
    """Tune + evaluate every model on a single seed split.

    `transformed` is the dict returned by features.transform_splits — keys
    'train' / 'val' / 'test', each holding 'X_scaled', 'X_discrete', 'y'.
    Tuning happens on train, the best estimator is refit on train+val, and
    the test set is touched once for reporting.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    X_train = transformed["train"]["X_scaled"]
    y_train = transformed["train"]["y"].to_numpy()
    X_val = transformed["val"]["X_scaled"]
    y_val = transformed["val"]["y"].to_numpy()
    X_test = transformed["test"]["X_scaled"]
    y_test = transformed["test"]["y"].to_numpy()

    # train+val combined for final refit
    X_trval = pd.concat([X_train, X_val], axis=0)
    y_trval = np.concatenate([y_train, y_val])

    summary_rows = []
    per_class_frames = []
    chosen_params: dict[str, dict] = {}

    for name, fit_fn, is_baseline, predict_fn in _model_specs():
        if is_baseline:
            model = fit_fn(X_trval, y_trval, seed=seed) \
                if "seed" in fit_fn.__code__.co_varnames \
                else fit_fn(X_trval, y_trval)
            preds = predict_fn(model, X_test) if predict_fn else model.predict(X_test)
            best_estimator = model
        else:
            gs = fit_fn(X_train, y_train, seed=seed)
            chosen_params[name] = gs.best_params_
            # Refit best estimator on train+val using the chosen hyperparameters
            best_estimator = gs.best_estimator_.__class__(**{**gs.best_estimator_.get_params(), **gs.best_params_})
            best_estimator.fit(X_trval, y_trval)
            preds = best_estimator.predict(X_test)

        # Metrics
        per_class = per_class_metrics(y_test, preds)
        per_class["model"] = name
        per_class_frames.append(per_class)
        macro = macro_f1(y_test, preds)
        summary_rows.append({"model": name, "macro_f1": macro})

        # Plots
        confusion_matrix_plot(
            y_test, preds,
            title=f"Confusion matrix — {name}",
            save_path=out_dir / f"confusion_{name}.png",
            normalize=True,
        )
        if name in {"logistic_regression", "random_forest"}:
            try:
                feature_importance_plot(
                    best_estimator,
                    feature_names=ALL_FEATURES,
                    save_path=out_dir / f"importance_{name}.png",
                    title=f"Feature importance — {name}",
                )
            except ValueError:
                pass

        # Persist the model so we can pull it open during interpretation
        joblib.dump(best_estimator, out_dir / f"model_{name}.pkl")

    summary = pd.DataFrame(summary_rows).sort_values("macro_f1", ascending=False)
    summary.to_csv(out_dir / "summary_macro_f1.csv", index=False)

    full_per_class = pd.concat(per_class_frames, ignore_index=True)
    full_per_class.to_csv(out_dir / "per_class_metrics.csv", index=False)

    if chosen_params:
        pd.DataFrame(
            [{"model": k, **v} for k, v in chosen_params.items()]
        ).to_csv(out_dir / "best_hyperparameters.csv", index=False)

    # Hypothesis checks
    best_overall = summary.iloc[0]
    h1_pass = bool(best_overall["macro_f1"] >= 0.75)
    rf_f1 = float(summary.set_index("model").loc["random_forest", "macro_f1"])
    lr_f1 = float(summary.set_index("model").loc["logistic_regression", "macro_f1"])
    svm_f1 = float(summary.set_index("model").loc["svm_rbf", "macro_f1"])
    h2_pass = bool(rf_f1 > lr_f1 and rf_f1 > svm_f1)

    with (out_dir / "summary.txt").open("w") as f:
        f.write("Classification summary (single seed)\n")
        f.write("=" * 35 + "\n")
        f.write(summary.to_string(index=False) + "\n\n")
        f.write(f"H1 (best macro-F1 ≥ 0.75): {'PASS' if h1_pass else 'FAIL'} "
                f"(best = {best_overall['model']} @ {best_overall['macro_f1']:.3f})\n")
        f.write(f"H2 (RF > LR & SVM):        {'PASS' if h2_pass else 'FAIL'} "
                f"(RF={rf_f1:.3f}, LR={lr_f1:.3f}, SVM={svm_f1:.3f})\n")

    return {
        "summary": summary.to_dict(orient="records"),
        "h1_pass": h1_pass,
        "h2_pass": h2_pass,
        "chosen_params": chosen_params,
    }


# ---------------------------------------------------------------------------
# Multi-seed harness
# ---------------------------------------------------------------------------

def run_multi_seed(
    df: pd.DataFrame,
    seeds: list[int] | None = None,
    out_dir: Path = CLASSIFY_DIR,
) -> pd.DataFrame:
    """Loop over seeds, retune + evaluate on each, collect long-format metrics.

    Returns a frame with columns (seed, model, metric, class, value), and
    writes both the long-format CSV and a tidy aggregated CI table.
    """
    seeds = seeds or EXTRA_SEEDS
    out_dir.mkdir(parents=True, exist_ok=True)

    long_rows: list[dict] = []

    for seed in seeds:
        splits = make_splits(df, seed=seed, save=False)
        transformed = transform_splits(df, splits, save=False)

        X_train = transformed["train"]["X_scaled"]
        y_train = transformed["train"]["y"].to_numpy()
        X_val = transformed["val"]["X_scaled"]
        y_val = transformed["val"]["y"].to_numpy()
        X_test = transformed["test"]["X_scaled"]
        y_test = transformed["test"]["y"].to_numpy()
        X_trval = pd.concat([X_train, X_val], axis=0)
        y_trval = np.concatenate([y_train, y_val])

        for name, fit_fn, is_baseline, predict_fn in _model_specs():
            if is_baseline:
                if "seed" in fit_fn.__code__.co_varnames:
                    model = fit_fn(X_trval, y_trval, seed=seed)
                else:
                    model = fit_fn(X_trval, y_trval)
                preds = predict_fn(model, X_test) if predict_fn else model.predict(X_test)
            else:
                gs = fit_fn(X_train, y_train, seed=seed)
                best = gs.best_estimator_.__class__(**{**gs.best_estimator_.get_params(), **gs.best_params_})
                best.fit(X_trval, y_trval)
                preds = best.predict(X_test)

            pcm = per_class_metrics(y_test, preds)
            for _, row in pcm.iterrows():
                for metric in ("precision", "recall", "f1"):
                    long_rows.append(
                        {
                            "seed": seed,
                            "model": name,
                            "metric": metric,
                            "class": row["class"],
                            "value": float(row[metric]),
                        }
                    )

    long_df = pd.DataFrame(long_rows)
    long_df.to_csv(out_dir / "metrics_long.csv", index=False)

    from .evaluate import aggregate_seeds  # local import to avoid cycles
    agg = aggregate_seeds(long_df)
    agg.to_csv(out_dir / "metrics_aggregated.csv", index=False)

    # Headline table: macro-F1 per model with CIs
    headline = (
        agg[(agg["metric"] == "f1") & (agg["class"] == "macro avg")]
        [["model", "mean", "ci95", "n"]]
        .sort_values("mean", ascending=False)
        .reset_index(drop=True)
    )
    headline.to_csv(out_dir / "headline_macro_f1.csv", index=False)

    with (out_dir / "summary_multi_seed.txt").open("w") as f:
        f.write("Multi-seed macro-F1 (mean ± 95% CI half-width)\n")
        f.write("=" * 50 + "\n")
        for _, r in headline.iterrows():
            f.write(f"  {r['model']:<22} {r['mean']:.3f} ± {r['ci95']:.3f}  (n={int(r['n'])})\n")

    return long_df
