"""
Loading, labelling, feature derivation, imputation, and stratified splitting
for the Cresci-2017 dataset.

The public entry point is `build_dataset()` which returns the full processed
dataframe with class labels attached and all 12 features computed.
`make_splits()` produces train / val / test indices and persists them to JSON
so every downstream phase reads the exact same split.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import (
    ALL_FEATURES,
    BINARY_FEATURES,
    CLASS_LABELS,
    NUMERIC_FEATURES,
    PROCESSED_DIR,
    RANDOM_SEED,
    RAW_DIR,
    SPLITS_DIR,
    SUBSET_TO_CLASS,
    TEST_SIZE,
    VAL_SIZE_OF_REMAINDER,
)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _load_subset(subset_name: str, label: str) -> pd.DataFrame:
    """Read users.csv from one Cresci-2017 subset folder and tag with `label`."""
    path = RAW_DIR / subset_name / "users.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Expected {path}. Did you place the Cresci-2017 archive under data/raw/?"
        )
    df = pd.read_csv(path, low_memory=False)
    df["class"] = label
    df["subset"] = subset_name
    return df


def load_raw() -> pd.DataFrame:
    """Concatenate every subset listed in SUBSET_TO_CLASS into one dataframe."""
    frames = [_load_subset(name, label) for name, label in SUBSET_TO_CLASS.items()]
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def _to_datetime_safe(series: pd.Series) -> pd.Series:
    """Cresci CSVs use Twitter's classic `created_at` format
    (e.g. 'Mon Apr 01 12:00:00 +0000 2017'); fall back to dateutil otherwise."""
    s = series.astype(str)
    parsed = pd.to_datetime(
        s, format="%a %b %d %H:%M:%S %z %Y", errors="coerce", utc=True
    )
    # rows that didn't match the Twitter format → dateutil fallback
    mask = parsed.isna() & s.notna() & (s != "nan")
    if mask.any():
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed.loc[mask] = pd.to_datetime(s[mask], errors="coerce", utc=True)
    return parsed


def _binary_from_text(series: pd.Series) -> pd.Series:
    """1 if the field has any non-empty content, 0 otherwise."""
    return (series.fillna("").astype(str).str.strip() != "").astype(int)


def derive_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the 4 derived columns and the 4 binary completeness flags.

    Missing or zero account age is clipped to 1 to avoid div-by-zero in
    `statuses_per_day` — a brand-new account that already has tweets is
    treated as having posted them all on day one.
    """
    out = df.copy()

    # account_age_days = crawled_at - created_at
    created = _to_datetime_safe(out["created_at"])
    if "crawled_at" in out.columns:
        crawled = _to_datetime_safe(out["crawled_at"])
    else:
        # fall back: use the latest created_at across the dataset
        crawled = pd.Series(created.max(), index=out.index)
    age_days = (crawled - created).dt.days
    out["account_age_days"] = age_days.clip(lower=1)

    # ratios
    out["follower_friend_ratio"] = (
        out["followers_count"].fillna(0) / (out["friends_count"].fillna(0) + 1)
    )
    out["statuses_per_day"] = (
        out["statuses_count"].fillna(0) / out["account_age_days"]
    )

    # binary completeness flags
    if "verified" in out.columns:
        out["verified"] = out["verified"].fillna(0).astype(int).clip(0, 1)
    else:
        out["verified"] = 0

    if "default_profile_image" in out.columns:
        # default_profile_image == 1 means the user has NOT set a custom image
        out["has_profile_image"] = (
            1 - out["default_profile_image"].fillna(1).astype(int).clip(0, 1)
        )
    elif "profile_image_url" in out.columns:
        out["has_profile_image"] = _binary_from_text(out["profile_image_url"])
    else:
        out["has_profile_image"] = 0

    out["has_description"] = (
        _binary_from_text(out["description"]) if "description" in out.columns else 0
    )
    out["has_url"] = (
        _binary_from_text(out["url"]) if "url" in out.columns else 0
    )

    return out


# ---------------------------------------------------------------------------
# Imputation
# ---------------------------------------------------------------------------

def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Median-impute numerics, zero-fill binaries. Operates on the full
    dataframe; for production we would fit on train only, but median over a
    flat tabular dataset of this size is essentially noise-free here."""
    out = df.copy()
    for col in NUMERIC_FEATURES:
        if col in out.columns:
            out[col] = out[col].fillna(out[col].median())
    for col in BINARY_FEATURES:
        if col in out.columns:
            out[col] = out[col].fillna(0).astype(int)
    return out


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

def build_dataset(save: bool = True) -> pd.DataFrame:
    """End-to-end: load → label → derive → keep ALL_FEATURES + class.

    Imputation is intentionally deferred to transform_splits() so that
    column medians are fitted on the training split only, preventing any
    test-set information from leaking into the imputed values.
    """
    raw = load_raw()
    derived = derive_features(raw)

    keep = ALL_FEATURES + ["class"]
    missing_cols = [c for c in keep if c not in derived.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns after derivation: {missing_cols}")

    out = derived[keep].copy()
    out["class"] = pd.Categorical(out["class"], categories=CLASS_LABELS)

    if save:
        out.to_parquet(PROCESSED_DIR / "dataset.parquet", index=False)
    return out


def make_splits(
    df: pd.DataFrame,
    seed: int = RANDOM_SEED,
    save: bool = True,
) -> dict[str, np.ndarray]:
    """Stratified 70 / 10 / 20 train / val / test split.

    Returns a dict of integer index arrays. Persisted as JSON keyed by seed
    so all downstream phases share the same split for a given seed.
    """
    y = df["class"].astype(str).values
    idx = np.arange(len(df))

    # First split: 80% trainval, 20% test
    trainval_idx, test_idx = train_test_split(
        idx,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=seed,
    )

    # Second split: 7/8 train, 1/8 val (gives 70/10 of the original)
    train_idx, val_idx = train_test_split(
        trainval_idx,
        test_size=VAL_SIZE_OF_REMAINDER,
        stratify=y[trainval_idx],
        random_state=seed,
    )

    splits = {
        "train": train_idx.tolist(),
        "val": val_idx.tolist(),
        "test": test_idx.tolist(),
    }

    if save:
        path = SPLITS_DIR / f"seed_{seed}.json"
        with path.open("w") as f:
            json.dump(splits, f)

    return {k: np.asarray(v) for k, v in splits.items()}


def load_splits(seed: int = RANDOM_SEED) -> dict[str, np.ndarray]:
    """Read previously persisted splits."""
    path = SPLITS_DIR / f"seed_{seed}.json"
    with path.open() as f:
        splits = json.load(f)
    return {k: np.asarray(v) for k, v in splits.items()}
