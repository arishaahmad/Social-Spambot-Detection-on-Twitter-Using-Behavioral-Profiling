"""
k-means clustering and unsupervised cluster validation (RQ3 / H3).

Operates on the standardized full feature matrix. Reports NMI, ARI, Purity,
and Silhouette against the four ground-truth labels and produces:
  - PCA projection coloured by true label vs cluster id
  - Elbow + silhouette sweep across k = 2..6
  - Hungarian-aligned cluster→class confusion matrix
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.metrics.cluster import contingency_matrix

from . import CLASS_LABELS, CLUSTER_DIR, RANDOM_SEED

sns.set_theme(style="whitegrid")


# ---------------------------------------------------------------------------
# k-means
# ---------------------------------------------------------------------------

def run_kmeans(
    X_scaled: np.ndarray,
    k: int = 4,
    seed: int = RANDOM_SEED,
) -> tuple[KMeans, np.ndarray]:
    """Fit KMeans with k-means++ init, n_init=10. Return (model, labels)."""
    model = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=10,
        random_state=seed,
    )
    labels = model.fit_predict(X_scaled)
    return model, labels


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def purity_score(y_true: np.ndarray, y_cluster: np.ndarray) -> float:
    """Cluster purity: sum of max class count per cluster / N.

    Uses sklearn.metrics.cluster.contingency_matrix, which (unlike
    `confusion_matrix`) is happy with mismatched label types — strings on
    one axis, integers on the other.
    """
    cm = contingency_matrix(y_true, y_cluster)
    return float(cm.max(axis=0).sum() / cm.sum())


def hungarian_alignment(y_true: np.ndarray, y_cluster: np.ndarray) -> dict[int, str]:
    """Map each cluster id to the ground-truth class that maximises overlap.

    Uses the Hungarian algorithm on the negated confusion matrix to pick the
    one-to-one mapping that maximises total agreement. Useful for plotting
    a cluster→class confusion matrix that lines up sensibly.
    """
    classes = sorted(set(np.unique(y_true).tolist() + CLASS_LABELS))
    classes = [c for c in CLASS_LABELS if c in classes] or sorted(np.unique(y_true).tolist())
    cluster_ids = sorted(np.unique(y_cluster).tolist())

    # Build cost matrix: rows = clusters, cols = classes; cost = -overlap
    cost = np.zeros((len(cluster_ids), len(classes)))
    for i, cid in enumerate(cluster_ids):
        for j, cls in enumerate(classes):
            cost[i, j] = -((y_cluster == cid) & (y_true == cls)).sum()

    # Pad to square if needed (rare — k=4 and n_classes=4 here)
    n = max(cost.shape)
    padded = np.zeros((n, n))
    padded[: cost.shape[0], : cost.shape[1]] = cost
    row_ind, col_ind = linear_sum_assignment(padded)

    mapping: dict[int, str] = {}
    for r, c in zip(row_ind, col_ind):
        if r < len(cluster_ids) and c < len(classes):
            mapping[cluster_ids[r]] = classes[c]
    return mapping


def evaluate_clustering(
    X_scaled: np.ndarray,
    y_true: np.ndarray,
    y_cluster: np.ndarray,
) -> dict[str, float]:
    """Bundle all clustering metrics into a single dict."""
    return {
        "NMI": float(normalized_mutual_info_score(y_true, y_cluster)),
        "ARI": float(adjusted_rand_score(y_true, y_cluster)),
        "Purity": purity_score(y_true, y_cluster),
        "Silhouette": float(silhouette_score(X_scaled, y_cluster)),
    }


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_pca_projection(
    X_scaled: np.ndarray,
    y_true: np.ndarray,
    y_cluster: np.ndarray,
    save_path: Path,
    seed: int = RANDOM_SEED,
) -> None:
    """Two side-by-side PCA scatter plots: ground truth vs cluster assignment."""
    pca = PCA(n_components=2, random_state=seed)
    coords = pca.fit_transform(X_scaled)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    palette = sns.color_palette("tab10", n_colors=len(CLASS_LABELS))
    for i, cls in enumerate(CLASS_LABELS):
        mask = y_true == cls
        axes[0].scatter(
            coords[mask, 0], coords[mask, 1],
            s=8, alpha=0.5, color=palette[i], label=cls,
        )
    axes[0].set_title("PCA — true labels")
    axes[0].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    axes[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    axes[0].legend(markerscale=2, fontsize=9)

    cluster_ids = sorted(np.unique(y_cluster).tolist())
    palette_c = sns.color_palette("Set2", n_colors=len(cluster_ids))
    for i, cid in enumerate(cluster_ids):
        mask = y_cluster == cid
        axes[1].scatter(
            coords[mask, 0], coords[mask, 1],
            s=8, alpha=0.5, color=palette_c[i], label=f"cluster {cid}",
        )
    axes[1].set_title("PCA — k-means cluster id")
    axes[1].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    axes[1].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    axes[1].legend(markerscale=2, fontsize=9)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_cluster_class_heatmap(
    y_true: np.ndarray,
    y_cluster: np.ndarray,
    save_path: Path,
) -> pd.DataFrame:
    """Cluster-id × class confusion heatmap with row-normalised proportions."""
    cluster_ids = sorted(np.unique(y_cluster).tolist())
    cm = pd.DataFrame(
        0,
        index=[f"cluster {c}" for c in cluster_ids],
        columns=CLASS_LABELS,
        dtype=float,
    )
    for cid in cluster_ids:
        for cls in CLASS_LABELS:
            cm.at[f"cluster {cid}", cls] = ((y_cluster == cid) & (y_true == cls)).sum()

    cm_norm = cm.div(cm.sum(axis=1).replace(0, 1), axis=0)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", ax=ax, vmin=0, vmax=1)
    ax.set_title("Cluster composition (row-normalised)")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return cm


def elbow_and_silhouette(
    X_scaled: np.ndarray,
    k_range: range = range(2, 7),
    seed: int = RANDOM_SEED,
    save_path: Path | None = None,
) -> pd.DataFrame:
    """Sweep k, return (k, inertia, silhouette). Optionally save the figure."""
    rows = []
    for k in k_range:
        model = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=seed)
        labels = model.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels) if k >= 2 else np.nan
        rows.append({"k": k, "inertia": float(model.inertia_), "silhouette": float(sil)})
    df = pd.DataFrame(rows)

    if save_path is not None:
        fig, ax1 = plt.subplots(figsize=(7, 4.5))
        ax2 = ax1.twinx()
        ax1.plot(df["k"], df["inertia"], "o-", color="steelblue", label="inertia")
        ax2.plot(df["k"], df["silhouette"], "s--", color="firebrick", label="silhouette")
        ax1.set_xlabel("k")
        ax1.set_ylabel("Inertia", color="steelblue")
        ax2.set_ylabel("Silhouette", color="firebrick")
        ax1.set_title("k-means: elbow + silhouette across k")
        fig.tight_layout()
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return df


# ---------------------------------------------------------------------------
# Phase orchestration
# ---------------------------------------------------------------------------

def run_clustering_phase(
    X_full_scaled: pd.DataFrame,
    y_full: pd.Series,
    out_dir: Path = CLUSTER_DIR,
    seed: int = RANDOM_SEED,
) -> dict:
    """Run k=4 clustering on the full standardized feature matrix and save
    every artefact the report will reference."""
    out_dir.mkdir(parents=True, exist_ok=True)
    X_arr = X_full_scaled.to_numpy()
    y_arr = y_full.to_numpy()

    model, labels = run_kmeans(X_arr, k=4, seed=seed)
    metrics = evaluate_clustering(X_arr, y_arr, labels)

    plot_pca_projection(X_arr, y_arr, labels, out_dir / "pca_projection.png", seed=seed)
    plot_cluster_class_heatmap(y_arr, labels, out_dir / "cluster_class_heatmap.png")

    sweep = elbow_and_silhouette(
        X_arr, k_range=range(2, 7), seed=seed, save_path=out_dir / "elbow_silhouette.png"
    )
    sweep.to_csv(out_dir / "k_sweep.csv", index=False)

    mapping = hungarian_alignment(y_arr, labels)

    pd.DataFrame([metrics]).to_csv(out_dir / "metrics.csv", index=False)
    with (out_dir / "summary.txt").open("w") as f:
        f.write("k-means clustering summary (k = 4)\n")
        f.write("=" * 35 + "\n")
        for k, v in metrics.items():
            f.write(f"  {k}: {v:.4f}\n")
        f.write(f"\nH3 (NMI ≥ 0.35): {'PASS' if metrics['NMI'] >= 0.35 else 'FAIL'}\n")
        f.write("\nHungarian-aligned cluster → class mapping:\n")
        for cid, cls in mapping.items():
            f.write(f"  cluster {cid} → {cls}\n")

    return {
        "metrics": metrics,
        "h3_pass": metrics["NMI"] >= 0.35,
        "mapping": mapping,
        "sweep": sweep.to_dict(orient="records"),
    }
