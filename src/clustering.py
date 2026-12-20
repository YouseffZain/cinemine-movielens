"""User taste clustering: K-means, Hierarchical (Ward), PCA projection, and scaling effect."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.preprocessing import ALL_GENRES

GENRE_SHARE_COLS: list[str] = [f"genre_share_{g}" for g in ALL_GENRES]


def build_clustering_matrix(user_profiles: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return raw-count and log-activity user feature matrices for clustering."""
    df_log = user_profiles[GENRE_SHARE_COLS + ["mean_rating"]].copy()
    df_log["log_n_ratings"] = np.log1p(user_profiles["n_ratings"])

    df_raw = user_profiles[GENRE_SHARE_COLS + ["mean_rating", "n_ratings"]].copy()
    return df_log, df_raw


def compute_sse(X: np.ndarray, labels: np.ndarray) -> float:
    """Compute exact within-cluster Sum of Squared Errors (SSE) for any label assignment."""
    sse = 0.0
    for lbl in np.unique(labels):
        pts = X[labels == lbl]
        centroid = pts.mean(axis=0)
        sse += float(np.sum((pts - centroid) ** 2))
    return sse


def run_kmeans_sweep(
    X_std: np.ndarray,
    k_range: range = range(2, 11),
    random_state: int = 42,
) -> pd.DataFrame:
    """Run K-means across k_range and collect SSE and Silhouette score."""
    rows: list[dict[str, Any]] = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = km.fit_predict(X_std)
        sil = float(silhouette_score(X_std, labels, sample_size=min(3000, len(X_std)), random_state=random_state))
        rows.append({"k": int(k), "sse": float(km.inertia_), "silhouette": sil})
    return pd.DataFrame(rows)


def _name_cluster(row: pd.Series, overall_means: pd.Series) -> str:
    """Generate a readable segment name from the top defining genres over dataset average."""
    diffs = (row[GENRE_SHARE_COLS] - overall_means[GENRE_SHARE_COLS]).sort_values(ascending=False)
    top2 = [c.replace("genre_share_", "") for c in diffs.head(2).index]
    if row["mean_rating"] >= overall_means["mean_rating"] + 0.25:
        mood = "Enthusiastic"
    elif row["mean_rating"] <= overall_means["mean_rating"] - 0.25:
        mood = "Critical"
    else:
        mood = "Balanced"
    return f"{mood} {'/'.join(top2)} Fans"


def run_clustering_comparison(
    user_profiles: pd.DataFrame,
    k_opt: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """Compare K-means and Hierarchical clustering, profile clusters, and evaluate scaling."""
    df_log, df_raw = build_clustering_matrix(user_profiles)

    std_scaler = StandardScaler()
    minmax_scaler = MinMaxScaler()

    X_std = std_scaler.fit_transform(df_log.to_numpy(dtype=float))
    X_minmax = minmax_scaler.fit_transform(df_log.to_numpy(dtype=float))
    X_unscaled = df_raw.to_numpy(dtype=float)

    sweep_df = run_kmeans_sweep(X_std, k_range=range(2, 11), random_state=random_state)

    # Primary K-means on StandardScaler
    km_std = KMeans(n_clusters=k_opt, n_init=20, random_state=random_state)
    km_labels = km_std.fit_predict(X_std)
    km_sse = float(km_std.inertia_)
    km_sil = float(silhouette_score(X_std, km_labels))

    # Hierarchical (Ward) on StandardScaler
    agg = AgglomerativeClustering(n_clusters=k_opt, linkage="ward")
    hier_labels = agg.fit_predict(X_std)
    hier_sse = compute_sse(X_std, hier_labels)
    hier_sil = float(silhouette_score(X_std, hier_labels))
    linkage_matrix = linkage(X_std, method="ward")

    # Scaling comparison for K-means (Part 5.4)
    km_unscaled = KMeans(n_clusters=k_opt, n_init=10, random_state=random_state)
    lbl_unscaled = km_unscaled.fit_predict(X_unscaled)

    km_minmax = KMeans(n_clusters=k_opt, n_init=10, random_state=random_state)
    lbl_minmax = km_minmax.fit_predict(X_minmax)

    # Evaluate Silhouette in original space vs scaled space for clarity
    scaling_comparison = pd.DataFrame(
        [
            {
                "method": f"K-Means (k={k_opt})",
                "scaling": "Unscaled (raw counts)",
                "sse_own_space": float(km_unscaled.inertia_),
                "silhouette": float(silhouette_score(X_unscaled, lbl_unscaled)),
            },
            {
                "method": f"K-Means (k={k_opt})",
                "scaling": "StandardScaler",
                "sse_own_space": km_sse,
                "silhouette": km_sil,
            },
            {
                "method": f"K-Means (k={k_opt})",
                "scaling": "MinMaxScaler",
                "sse_own_space": float(km_minmax.inertia_),
                "silhouette": float(silhouette_score(X_minmax, lbl_minmax)),
            },
        ]
    )

    # 2D PCA for visualization
    pca = PCA(n_components=2, random_state=random_state)
    pca_coords = pca.fit_transform(X_std)

    clustered_users = user_profiles.copy()
    clustered_users["cluster_kmeans"] = km_labels
    clustered_users["cluster_hierarchical"] = hier_labels
    clustered_users["pca_1"] = pca_coords[:, 0]
    clustered_users["pca_2"] = pca_coords[:, 1]

    # Cluster profiles & names
    overall_means = clustered_users[GENRE_SHARE_COLS + ["mean_rating", "n_ratings"]].mean()
    profile_cols = ["n_ratings", "mean_rating"] + GENRE_SHARE_COLS
    cluster_summary = clustered_users.groupby("cluster_kmeans")[profile_cols].mean()
    cluster_summary["user_count"] = clustered_users.groupby("cluster_kmeans").size()
    cluster_summary["user_pct"] = (cluster_summary["user_count"] / len(clustered_users)) * 100.0
    cluster_summary["segment_name"] = cluster_summary.apply(
        lambda r: _name_cluster(r, overall_means), axis=1
    )

    name_map = cluster_summary["segment_name"].to_dict()
    clustered_users["segment_name"] = clustered_users["cluster_kmeans"].map(name_map)

    method_comparison = pd.DataFrame(
        [
            {
                "method": f"K-Means (k={k_opt})",
                "sse": km_sse,
                "silhouette": km_sil,
            },
            {
                "method": f"Hierarchical Ward (k={k_opt})",
                "sse": hier_sse,
                "silhouette": hier_sil,
            },
        ]
    )

    ari = float(adjusted_rand_score(km_labels, hier_labels))
    crosstab = pd.crosstab(
        clustered_users["cluster_kmeans"],
        clustered_users["cluster_hierarchical"],
    )

    return {
        "sweep": sweep_df,
        "method_comparison": method_comparison,
        "scaling_comparison": scaling_comparison,
        "clustered_users": clustered_users,
        "cluster_summary": cluster_summary,
        "crosstab": crosstab,
        "ari_kmeans_vs_hier": ari,
        "linkage_matrix": linkage_matrix,
        "pca_explained_variance": [float(v) for v in pca.explained_variance_ratio_],
        "kmeans_model": km_std,
        "scaler": std_scaler,
        "feature_cols": df_log.columns.tolist(),
    }
