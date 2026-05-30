"""
End-to-end pipeline runner.

Usage:
    python -m src.run_pipeline             # run everything
    python -m src.run_pipeline --phase 2   # run only phase N
    python -m src.run_pipeline --skip-multiseed   # skip phase 6 (slowest)

Phases:
    1  EDA quick check (shape + class counts + missingness)
    2  Preprocessing: build dataset, split, fit transforms, persist
    3  Association rule mining
    4  Clustering
    5  Classification — single canonical seed
    6  Multi-seed CI run
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from . import CLASSIFY_DIR, EDA_DIR, EXTRA_SEEDS, PROCESSED_DIR, RANDOM_SEED
from .arm import run_arm_phase
from .classify import run_classification_phase, run_multi_seed
from .cluster import run_clustering_phase
from .features import transform_splits
from .preprocess import build_dataset, make_splits


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _banner(text: str) -> None:
    print()
    print("=" * 70)
    print(text)
    print("=" * 70)


def _load_or_build_dataset() -> pd.DataFrame:
    cached = PROCESSED_DIR / "dataset.parquet"
    if cached.exists():
        return pd.read_parquet(cached)
    return build_dataset(save=True)


# ---------------------------------------------------------------------------
# EDA plot helpers
# ---------------------------------------------------------------------------

_CLASS_ORDER  = ["GEN", "SOC", "TRD", "FAK"]
_CLASS_COLORS = {"GEN": "#4C72B0", "SOC": "#DD8452", "TRD": "#55A868", "FAK": "#C44E52"}
_NUMERIC_COLS = [
    "followers_count", "friends_count", "statuses_count",
    "favourites_count", "listed_count", "account_age_days",
    "follower_friend_ratio", "statuses_per_day",
]
_BINARY_COLS = ["verified", "has_profile_image", "has_description", "has_url"]


def _plot_numeric_distributions(df: pd.DataFrame) -> None:
    clip_pct = 0.99
    plot_df = df[_NUMERIC_COLS + ["class"]].copy()
    for col in _NUMERIC_COLS:
        cap = plot_df[col].quantile(clip_pct)
        plot_df[col] = plot_df[col].clip(upper=cap)

    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    axes = axes.flatten()
    for ax, col in zip(axes, _NUMERIC_COLS):
        sns.kdeplot(
            data=plot_df, x=col, hue="class",
            hue_order=_CLASS_ORDER,
            palette=_CLASS_COLORS,
            ax=ax, linewidth=1.8,
            warn_singular=False,
        )
        ax.set_title(col, fontsize=9)
        ax.set_xlabel("")
        ax.set_ylabel("Density", fontsize=8)
        ax.tick_params(labelsize=7)
        legend = ax.get_legend()
        if legend:
            legend.set_title("Class")
            plt.setp(legend.get_texts(), fontsize=7)
            plt.setp(legend.get_title(), fontsize=7)
    fig.suptitle("Numeric Feature Distributions by Class\n(clipped at 99th percentile)", fontsize=12)
    fig.tight_layout()
    fig.savefig(EDA_DIR / "numeric_distributions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_binary_rates(df: pd.DataFrame) -> None:
    rates = (
        df.groupby("class")[_BINARY_COLS]
        .mean()
        .loc[_CLASS_ORDER]
        .reset_index()
        .melt(id_vars="class", var_name="feature", value_name="rate")
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(
        data=rates, x="feature", y="rate", hue="class",
        hue_order=_CLASS_ORDER,
        palette=_CLASS_COLORS,
        ax=ax,
    )
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Proportion with flag = 1")
    ax.set_xlabel("")
    ax.set_title("Binary Profile Flags by Class")
    ax.legend(title="Class", bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(EDA_DIR / "binary_rates.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Phase 1 — EDA smoke check
# ---------------------------------------------------------------------------

def phase_1_eda() -> pd.DataFrame:
    _banner("PHASE 1 — EDA quick check")
    df = build_dataset(save=True)
    print(f"Total rows: {len(df):,}")
    print(f"Columns:    {list(df.columns)}")

    # class distribution
    class_counts = df["class"].value_counts().rename_axis("class").reset_index(name="count")
    class_counts["pct"] = (class_counts["count"] / len(df) * 100).round(2)
    class_counts.to_csv(EDA_DIR / "class_distribution.csv", index=False)
    print("\nClass counts:")
    print(df["class"].value_counts().to_string())

    # missing values
    missing = df.isna().sum()
    missing_df = missing.rename_axis("feature").reset_index(name="missing_count")
    missing_df["missing_pct"] = (missing_df["missing_count"] / len(df) * 100).round(2)
    missing_df.to_csv(EDA_DIR / "missing_values.csv", index=False)
    if missing.any():
        print("\nMissing per column:")
        print(missing[missing > 0].to_string())
    else:
        print("\nNo missing values.")

    # feature statistics
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    df[numeric_cols].describe().T.to_csv(EDA_DIR / "feature_stats.csv")

    # per-class feature means
    df.groupby("class")[numeric_cols].mean().T.to_csv(EDA_DIR / "feature_means_by_class.csv")

    # correlation matrix
    df[numeric_cols].corr().to_csv(EDA_DIR / "correlation_matrix.csv")

    # plots
    _plot_numeric_distributions(df)
    _plot_binary_rates(df)

    print(f"\nEDA artifacts saved to {EDA_DIR}.")
    return df


# ---------------------------------------------------------------------------
# Phase 2 — Preprocessing
# ---------------------------------------------------------------------------

def phase_2_preprocess(df: pd.DataFrame | None = None):
    _banner("PHASE 2 — Preprocessing")
    if df is None:
        df = _load_or_build_dataset()
    splits = make_splits(df, seed=RANDOM_SEED, save=True)
    transformed = transform_splits(df, splits, save=True)
    print(
        f"Train / val / test sizes: "
        f"{len(splits['train'])} / {len(splits['val'])} / {len(splits['test'])}"
    )
    print(f"Processed parquets and transforms saved under {PROCESSED_DIR}.")
    return df, splits, transformed


# ---------------------------------------------------------------------------
# Phase 3 — ARM
# ---------------------------------------------------------------------------

def phase_3_arm(transformed: dict | None = None):
    _banner("PHASE 3 — Association rule mining")
    if transformed is None:
        df = _load_or_build_dataset()
        splits = make_splits(df, seed=RANDOM_SEED, save=True)
        transformed = transform_splits(df, splits, save=True)
    summary = run_arm_phase(
        transformed["train"]["X_discrete"],
        transformed["train"]["y"],
    )
    print(f"Total rules retained: {summary['n_rules_total']}")
    print("Rules per class:    ", summary["n_rules_per_class"])
    print("Strong (≥0.70) rules per class:", summary["h4_strong_rules_per_class"])
    print(f"H4 (≥5 strong rules per class): {'PASS' if summary['h4_pass'] else 'FAIL'}")
    if summary["source"] != "global":
        print(f"  ↳ used per-class fallback for under-represented classes")
    return summary


# ---------------------------------------------------------------------------
# Phase 4 — Clustering
# ---------------------------------------------------------------------------

def phase_4_cluster(transformed: dict | None = None):
    _banner("PHASE 4 — Clustering")
    if transformed is None:
        df = _load_or_build_dataset()
        splits = make_splits(df, seed=RANDOM_SEED, save=True)
        transformed = transform_splits(df, splits, save=True)

    # Cluster the union of all three splits — clustering is unsupervised
    # so combining splits introduces no leakage.
    X_full = pd.concat(
        [transformed[s]["X_scaled"] for s in ("train", "val", "test")],
        axis=0,
    )
    y_full = pd.concat(
        [transformed[s]["y"] for s in ("train", "val", "test")],
        axis=0,
    )
    summary = run_clustering_phase(X_full, y_full, seed=RANDOM_SEED)
    m = summary["metrics"]
    print(
        f"NMI={m['NMI']:.3f}  ARI={m['ARI']:.3f}  "
        f"Purity={m['Purity']:.3f}  Silhouette={m['Silhouette']:.3f}"
    )
    print(f"H3 (NMI ≥ 0.35): {'PASS' if summary['h3_pass'] else 'FAIL'}")
    print("Hungarian-aligned mapping:", summary["mapping"])
    return summary


# ---------------------------------------------------------------------------
# Phase 5 — Classification (single seed)
# ---------------------------------------------------------------------------

def phase_5_classify(transformed: dict | None = None):
    _banner("PHASE 5 — Classification (single seed)")
    if transformed is None:
        df = _load_or_build_dataset()
        splits = make_splits(df, seed=RANDOM_SEED, save=True)
        transformed = transform_splits(df, splits, save=True)
    summary = run_classification_phase(transformed, seed=RANDOM_SEED)
    print("Macro-F1 per model (best first):")
    for row in summary["summary"]:
        print(f"  {row['model']:<22} {row['macro_f1']:.3f}")
    print(f"H1 (best macro-F1 ≥ 0.75): {'PASS' if summary['h1_pass'] else 'FAIL'}")
    print(f"H2 (RF beats LR & SVM):    {'PASS' if summary['h2_pass'] else 'FAIL'}")
    if summary["chosen_params"]:
        print("Chosen hyperparameters:")
        for model, params in summary["chosen_params"].items():
            print(f"  {model}: {params}")
    return summary


# ---------------------------------------------------------------------------
# Phase 6 — Multi-seed CI
# ---------------------------------------------------------------------------

def phase_6_multi_seed(df: pd.DataFrame | None = None):
    _banner(f"PHASE 6 — Multi-seed CI run (seeds = {EXTRA_SEEDS})")
    if df is None:
        df = _load_or_build_dataset()
    long_df = run_multi_seed(df, seeds=EXTRA_SEEDS)
    headline = pd.read_csv(CLASSIFY_DIR / "headline_macro_f1.csv") \
        if (CLASSIFY_DIR / "headline_macro_f1.csv").exists() else None
    if headline is not None:
        print("Macro-F1 mean ± 95% CI:")
        for _, r in headline.iterrows():
            print(f"  {r['model']:<22} {r['mean']:.3f} ± {r['ci95']:.3f}  (n={int(r['n'])})")
    return long_df


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

PHASES = {
    1: phase_1_eda,
    2: phase_2_preprocess,
    3: phase_3_arm,
    4: phase_4_cluster,
    5: phase_5_classify,
    6: phase_6_multi_seed,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        type=int,
        choices=list(PHASES.keys()),
        help="Run only this phase (default: run all).",
    )
    parser.add_argument(
        "--skip-multiseed",
        action="store_true",
        help="Skip the slow multi-seed phase (6).",
    )
    args = parser.parse_args(argv)

    t0 = time.time()
    if args.phase is not None:
        PHASES[args.phase]()
    else:
        df = phase_1_eda()
        df, splits, transformed = phase_2_preprocess(df)
        phase_3_arm(transformed)
        phase_4_cluster(transformed)
        phase_5_classify(transformed)
        if not args.skip_multiseed:
            phase_6_multi_seed(df)
    elapsed = time.time() - t0
    print(f"\nTotal elapsed: {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
