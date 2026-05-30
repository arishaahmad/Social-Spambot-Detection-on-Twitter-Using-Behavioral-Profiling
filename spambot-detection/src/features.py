"""
Scaling and discretization transforms.

The golden rule: fit on train only, transform train / val / test with the
same fitted object. Both transforms are persisted to disk so the rest of
the pipeline reads them rather than re-fitting.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler

from . import (
    ALL_FEATURES,
    APRIORI_N_BINS,
    BINARY_FEATURES,
    NUMERIC_FEATURES,
    PROCESSED_DIR,
    RESULTS_DIR,
)

SCALER_PATH = RESULTS_DIR / "scaler.pkl"
DISCRETIZER_PATH = RESULTS_DIR / "discretizer.pkl"


# ---------------------------------------------------------------------------
# Imputation — fit on train only, apply to all splits
# ---------------------------------------------------------------------------

def _impute(X: pd.DataFrame, train_medians: pd.Series) -> pd.DataFrame:
    """Fill numeric NaNs with train-fitted medians; zero-fill binary flags."""
    out = X.copy()
    for col in NUMERIC_FEATURES:
        if col in out.columns:
            out[col] = out[col].fillna(train_medians[col])
    for col in BINARY_FEATURES:
        if col in out.columns:
            out[col] = out[col].fillna(0).astype(int)
    return out


# ---------------------------------------------------------------------------
# Scaling — for clustering and the linear classifiers
# ---------------------------------------------------------------------------

def fit_scaler(X_train: pd.DataFrame) -> StandardScaler:
    """Fit a StandardScaler on the numeric features of the training split."""
    scaler = StandardScaler()
    scaler.fit(X_train[NUMERIC_FEATURES].values)
    joblib.dump(scaler, SCALER_PATH)
    return scaler


def apply_scaler(X: pd.DataFrame, scaler: StandardScaler) -> pd.DataFrame:
    """Standardize numeric columns; pass binaries through untouched."""
    out = X.copy()
    out[NUMERIC_FEATURES] = scaler.transform(X[NUMERIC_FEATURES].values)
    return out[ALL_FEATURES]


def load_scaler() -> StandardScaler:
    return joblib.load(SCALER_PATH)


# ---------------------------------------------------------------------------
# Discretization — for Apriori
# ---------------------------------------------------------------------------

def fit_discretizer(X_train: pd.DataFrame) -> KBinsDiscretizer:
    """Equal-frequency binning of numeric features into low / med / high."""
    disc = KBinsDiscretizer(
        n_bins=APRIORI_N_BINS,
        strategy="quantile",
        encode="ordinal",
    )
    disc.fit(X_train[NUMERIC_FEATURES].values)
    joblib.dump(disc, DISCRETIZER_PATH)
    return disc


def apply_discretizer(X: pd.DataFrame, disc: KBinsDiscretizer) -> pd.DataFrame:
    """Return a dataframe of bin-label strings, one column per feature.

    Numeric features become e.g. `followers_count_low`; binary features are
    rendered as `verified_0` / `verified_1` so they all sit in the same
    transaction encoding for Apriori.
    """
    bins = disc.transform(X[NUMERIC_FEATURES].values).astype(int)
    bin_names = ["low", "medium", "high"]
    out = pd.DataFrame(index=X.index)
    for i, col in enumerate(NUMERIC_FEATURES):
        out[col] = [f"{col}_{bin_names[b]}" for b in bins[:, i]]
    for col in [c for c in ALL_FEATURES if c not in NUMERIC_FEATURES]:
        out[col] = X[col].astype(int).astype(str).map(lambda v: f"{col}_{v}")
    return out


def load_discretizer() -> KBinsDiscretizer:
    return joblib.load(DISCRETIZER_PATH)


# ---------------------------------------------------------------------------
# Convenience: apply both transforms to a full dataset given splits
# ---------------------------------------------------------------------------

def transform_splits(
    df: pd.DataFrame,
    splits: dict[str, np.ndarray],
    save: bool = True,
) -> dict[str, dict[str, pd.DataFrame | pd.Series]]:
    """Fit on train, transform all three splits, return scaled + discretized
    versions plus the labels. When save=True persists scaler, discretizer,
    and per-split parquets; multi-seed runs pass save=False to keep the
    canonical seed=42 artifacts on disk untouched."""
    X = df[ALL_FEATURES]
    y = df["class"].astype(str)

    # Fit imputation medians on train only to avoid leaking test distribution.
    X_train_raw = X.iloc[splits["train"]]
    train_medians = X_train_raw[NUMERIC_FEATURES].median()
    X_train = _impute(X_train_raw, train_medians)

    if save:
        scaler = fit_scaler(X_train)
        disc = fit_discretizer(X_train)
    else:
        scaler = StandardScaler().fit(X_train[NUMERIC_FEATURES].values)
        disc = KBinsDiscretizer(
            n_bins=APRIORI_N_BINS, strategy="quantile", encode="ordinal"
        ).fit(X_train[NUMERIC_FEATURES].values)

    out: dict[str, dict[str, pd.DataFrame | pd.Series]] = {}
    for name, idx in splits.items():
        X_imp = _impute(X.iloc[idx], train_medians)
        out[name] = {
            "X_scaled": apply_scaler(X_imp, scaler),
            "X_discrete": apply_discretizer(X_imp, disc),
            "y": y.iloc[idx],
        }
        if save:
            out[name]["X_scaled"].to_parquet(PROCESSED_DIR / f"X_{name}_scaled.parquet")
            out[name]["X_discrete"].to_parquet(PROCESSED_DIR / f"X_{name}_discrete.parquet")
            out[name]["y"].to_frame("class").to_parquet(PROCESSED_DIR / f"y_{name}.parquet")
    return out
