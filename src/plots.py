"""Visualization suite for Parts 2, 3, and 5 of the CineMine MovieLens 1M project."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from scipy.cluster.hierarchy import dendrogram

from src.preprocessing import ALL_GENRES

sns.set_theme(style="whitegrid", context="notebook", palette="deep")


def _save_fig(fig: plt.Figure, out_dir: Path | str | None, filename: str) -> plt.Figure:
    """Save figure to out_dir/filename if out_dir is provided."""
    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path / filename, dpi=150, bbox_inches="tight")
    return fig


def plot_time_series_control_limits(
    ratings_clean: pd.DataFrame,
    out_dir: Path | str | None = "figures",
    palette: dict[str, str] | None = None,
) -> plt.Figure:
    """Fig 01: Weekly rating volume & average rating with 4-week rolling mean and ±3σ control limits."""
    tones = {
        "weekly": "#1f77b4",
        "rolling": "#d62728",
        "mean": "#2ca02c",
        "limits": "#ff7f0e",
    }
    if palette:
        tones.update(palette)
    weekly = (
        ratings_clean.set_index("datetime")["rating"]
        .resample("W")
        .agg(count="count", mean="mean")
        .dropna()
    )
    # Trim partial boundary weeks if tiny (<100) so control limits aren't skewed by 1-day tail
    if len(weekly) > 4:
        weekly = weekly.iloc[1:-1]

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)

    for ax, col, ylabel, title in [
        (axes[0], "count", "Weekly Rating Count", "Weekly Rating Volume with 4-Week Rolling Mean & ±3σ Control Limits"),
        (axes[1], "mean", "Weekly Mean Rating", "Weekly Average Rating with 4-Week Rolling Mean & ±3σ Control Limits"),
    ]:
        series = weekly[col]
        roll = series.rolling(4, min_periods=1).mean()
        mu = float(series.mean())
        sigma = float(series.std())
        ucl = mu + 3 * sigma
        lcl = max(0.0, mu - 3 * sigma)

        ax.plot(weekly.index, series, color=tones["weekly"], alpha=0.65, linewidth=1.2, label="Weekly Value")
        ax.plot(weekly.index, roll, color=tones["rolling"], linewidth=2.2, label="4-Week Rolling Mean")
        ax.axhline(mu, color=tones["mean"], linestyle="--", linewidth=1.2, label=f"Mean ({mu:.2f})")
        ax.axhline(ucl, color=tones["limits"], linestyle=":", linewidth=1.5, label=f"UCL (+3σ = {ucl:.2f})")
        ax.axhline(lcl, color=tones["limits"], linestyle=":", linewidth=1.5, label=f"LCL (-3σ = {lcl:.2f})")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=9, ncol=2)

    axes[1].set_xlabel("Date")
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig01_time_series_control_limits.png")


def plot_bar_charts(
    ratings_clean: pd.DataFrame,
    out_dir: Path | str | None = "figures",
    palette: dict[str, Any] | None = None,
    edgecolor: str = "black",
) -> plt.Figure:
    """Fig 02: Class counts (Liked vs Disliked), Top 10 most-rated movies, and ratings per genre."""
    tones = palette or {}
    fig, axes = plt.subplots(1, 3, figsize=(19, 6))

    # Panel 1: Liked vs Disliked
    class_counts = ratings_clean["liked"].map({1: "Liked (>=4 stars)", 0: "Not Liked (<=3 stars)"}).value_counts()
    colors = tones.get("classes", ["#2ca02c", "#d62728"])
    bars = axes[0].bar(class_counts.index, class_counts.values, color=colors, edgecolor=edgecolor)
    axes[0].set_title("Target Class Counts (Liked vs Not Liked)")
    axes[0].set_ylabel("Number of Ratings")
    for b in bars:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height(), f"{int(b.get_height()):,}", ha="center", va="bottom", fontsize=9)

    # Panel 2: Top 10 most-rated movies
    top10 = ratings_clean["display_title"].value_counts().head(10).sort_values()
    axes[1].barh(top10.index, top10.values, color=tones.get("top_movies", "#1f77b4"), edgecolor=edgecolor)
    axes[1].set_title("Top 10 Most-Rated Movies")
    axes[1].set_xlabel("Number of Ratings")
    axes[1].tick_params(axis="y", labelsize=8.5)

    # Panel 3: Ratings per genre
    genre_counts = pd.Series(
        {g: int(ratings_clean[f"genre_{g}"].sum()) for g in ALL_GENRES}
    ).sort_values()
    axes[2].barh(genre_counts.index, genre_counts.values, color=tones.get("genres", "#9467bd"), edgecolor=edgecolor)
    axes[2].set_title("Total Ratings per Genre")
    axes[2].set_xlabel("Number of Ratings")
    axes[2].tick_params(axis="y", labelsize=8.5)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig02_bar_charts.png")


def plot_histograms_and_qq(
    user_profiles: pd.DataFrame,
    movie_profiles: pd.DataFrame,
    out_dir: Path | str | None = "figures",
) -> plt.Figure:
    """Fig 03: Histograms for numeric features + Q-Q plot of user mean rating."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    sns.histplot(user_profiles["n_ratings"], bins=50, kde=True, ax=axes[0, 0], color="#1f77b4")
    axes[0, 0].set_title("Distribution of Ratings per User (Skewed)")
    axes[0, 0].set_xlabel("Number of Ratings")

    sns.histplot(user_profiles["mean_rating"], bins=40, kde=True, ax=axes[0, 1], color="#2ca02c")
    axes[0, 1].set_title("Distribution of User Mean Rating")
    axes[0, 1].set_xlabel("Mean Rating")

    sns.histplot(movie_profiles["year"], bins=40, kde=False, ax=axes[1, 0], color="#ff7f0e")
    axes[1, 0].set_title("Distribution of Movie Release Year")
    axes[1, 0].set_xlabel("Release Year")

    stats.probplot(user_profiles["mean_rating"].dropna(), dist="norm", plot=axes[1, 1])
    axes[1, 1].set_title("Q-Q Plot: User Mean Rating vs. Normal Distribution")

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig03_histograms_and_qq.png")


def plot_pie_charts(
    ratings_clean: pd.DataFrame,
    out_dir: Path | str | None = "figures",
) -> plt.Figure:
    """Fig 04: Share of star ratings (1-5) and binary Liked vs Not Liked share."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    star_counts = ratings_clean["rating"].value_counts().sort_index()
    axes[0].pie(
        star_counts.values,
        labels=[f"{s} stars" for s in star_counts.index],
        autopct="%1.1f%%",
        startangle=140,
        colors=sns.color_palette("viridis", len(star_counts)),
    )
    axes[0].set_title("Share of Star Ratings (1 to 5 Stars)")

    liked_counts = ratings_clean["liked"].map({1: "Liked (4-5 stars)", 0: "Not Liked (1-3 stars)"}).value_counts()
    axes[1].pie(
        liked_counts.values,
        labels=liked_counts.index,
        autopct="%1.1f%%",
        startangle=140,
        colors=["#2ca02c", "#d62728"],
    )
    axes[1].set_title("Binary Target Share (Liked vs Not Liked)")

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig04_pie_chart.png")


def plot_boxplots_before_after(
    pre_numeric: dict[str, pd.Series],
    post_numeric: dict[str, pd.Series],
    out_dir: Path | str | None = "figures",
) -> plt.Figure:
    """Fig 05: Box plots for key numeric features before vs after error cleaning (+ log view)."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # User n_ratings (raw vs log1p)
    sns.boxplot(
        data=[pre_numeric["user_n_ratings"].values, post_numeric["user_n_ratings"].values],
        ax=axes[0, 0],
        palette=["#8da0cb", "#66c2a5"],
    )
    axes[0, 0].set_xticks([0, 1])
    axes[0, 0].set_xticklabels(["Before Cleaning", "After Error Cleaning"])
    axes[0, 0].set_title("User Rating Count (Valid Extreme Users Preserved)")
    axes[0, 0].set_ylabel("n_ratings")

    sns.boxplot(
        data=[np.log1p(pre_numeric["user_n_ratings"].values), np.log1p(post_numeric["user_n_ratings"].values)],
        ax=axes[0, 1],
        palette=["#8da0cb", "#66c2a5"],
    )
    axes[0, 1].set_xticks([0, 1])
    axes[0, 1].set_xticklabels(["Before Cleaning", "After Error Cleaning"])
    axes[0, 1].set_title("Log(1 + User Rating Count) Before vs After")
    axes[0, 1].set_ylabel("log1p(n_ratings)")

    sns.boxplot(
        data=[pre_numeric["user_mean_rating"].values, post_numeric["user_mean_rating"].values],
        ax=axes[1, 0],
        palette=["#8da0cb", "#66c2a5"],
    )
    axes[1, 0].set_xticks([0, 1])
    axes[1, 0].set_xticklabels(["Before Cleaning", "After Error Cleaning"])
    axes[1, 0].set_title("User Mean Rating Before vs After Error Cleaning")
    axes[1, 0].set_ylabel("mean_rating")

    sns.boxplot(
        data=[pre_numeric["movie_year"].values, post_numeric["movie_year"].values],
        ax=axes[1, 1],
        palette=["#8da0cb", "#66c2a5"],
    )
    axes[1, 1].set_xticks([0, 1])
    axes[1, 1].set_xticklabels(["Before Cleaning", "After Imputation"])
    axes[1, 1].set_title("Movie Release Year Before vs After Cleaning")
    axes[1, 1].set_ylabel("Release Year")

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig05_boxplots_before_after.png")


def plot_scatter_bubble_anomalies(
    scored_df: pd.DataFrame,
    out_dir: Path | str | None = "figures",
) -> plt.Figure:
    """Fig 06: 2D scatter/bubble plot of n_ratings vs mean_rating colored by normal/anomaly."""
    fig, ax = plt.subplots(figsize=(11, 7))

    normal = scored_df[~scored_df["is_bot"]]
    bots = scored_df[scored_df["is_bot"]]

    ax.scatter(
        normal["n_ratings"],
        normal["mean_rating"],
        s=np.clip(normal["ratings_per_day"] * 3.0, 15, 250),
        c="#1f77b4",
        alpha=0.45,
        edgecolors="white",
        linewidth=0.4,
        label="Real Users (bubble size = ratings/day)",
    )
    ax.scatter(
        bots["n_ratings"],
        bots["mean_rating"],
        s=np.clip(bots["ratings_per_day"] * 1.5, 45, 320),
        c="#d62728",
        alpha=0.88,
        edgecolors="black",
        linewidth=0.8,
        marker="^",
        label="Injected Bot Accounts",
    )

    ax.set_xlabel("Total Ratings per User (n_ratings)")
    ax.set_ylabel("Mean Rating")
    ax.set_title("User Behavior Bubble Plot: Volume vs. Mean Rating (Bubble Size = Ratings/Day)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig06_scatter_bubble_anomalies.png")


def plot_anomaly_score_plot(
    scored_real: pd.DataFrame,
    z_thresh: float = 3.0,
    mahal_thresh: float = 4.10,
    out_dir: Path | str | None = "figures",
) -> plt.Figure:
    """Fig 07: Histogram of max |z| and Mahalanobis distance with vertical threshold lines."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    sns.histplot(scored_real["max_abs_z"], bins=60, ax=axes[0], color="#1f77b4", kde=False)
    axes[0].axvline(z_thresh, color="#d62728", linestyle="--", linewidth=2, label=f"Threshold |z| = {z_thresh:.2f}")
    axes[0].set_title("Anomaly Score Distribution: Max |Z-Score| (Real Users)")
    axes[0].set_xlabel("Max |z| across Profile Features")
    axes[0].set_ylabel("User Count")
    axes[0].set_yscale("log")
    axes[0].legend()

    sns.histplot(scored_real["mahalanobis_dist"], bins=60, ax=axes[1], color="#9467bd", kde=False)
    axes[1].axvline(
        mahal_thresh,
        color="#d62728",
        linestyle="--",
        linewidth=2,
        label=f"Threshold chi2(0.99) = {mahal_thresh:.2f}",
    )
    axes[1].set_title("Anomaly Score Distribution: Mahalanobis Distance (Real Users)")
    axes[1].set_xlabel("Mahalanobis Distance")
    axes[1].set_ylabel("User Count")
    axes[1].set_yscale("log")
    axes[1].legend()

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig07_anomaly_score_plot.png")


def plot_outlier_roc_pr(
    outlier_eval: dict[str, Any],
    out_dir: Path | str | None = "figures",
) -> plt.Figure:
    """Fig 08: ROC and Precision-Recall curves for all 5 outlier detection methods on same axes."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    metrics_df = outlier_eval["metrics"].set_index("method")
    curves = outlier_eval["curves"]

    for name, cdata in curves.items():
        roc_auc = metrics_df.loc[name, "roc_auc"]
        pr_auc = metrics_df.loc[name, "pr_auc"]
        axes[0].plot(cdata["fpr"], cdata["tpr"], linewidth=2, label=f"{name} (AUC={roc_auc:.3f})")
        axes[1].plot(cdata["rec_curve"], cdata["prec_curve"], linewidth=2, label=f"{name} (AP={pr_auc:.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("Outlier Detection ROC Curves (Synthetic Bot Benchmark)")
    axes[0].legend(loc="lower right", fontsize=9)

    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Outlier Detection Precision-Recall Curves (Imbalanced)")
    axes[1].legend(loc="lower left", fontsize=9)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig08_outlier_roc_pr.png")


def plot_outlier_metrics_bar(
    outlier_metrics: pd.DataFrame,
    out_dir: Path | str | None = "figures",
) -> plt.Figure:
    """Fig 09: Grouped bar chart of Precision, Recall, F1, and ROC-AUC for outlier methods."""
    melted = outlier_metrics.melt(
        id_vars="method",
        value_vars=["precision", "recall", "f1", "roc_auc"],
        var_name="Metric",
        value_name="Score",
    )
    fig, ax = plt.subplots(figsize=(11, 5.5))
    sns.barplot(data=melted, x="method", y="Score", hue="Metric", ax=ax)
    ax.set_ylim(0, 1.08)
    ax.set_title("Outlier Detection Method Comparison")
    ax.set_xlabel("Method")
    ax.tick_params(axis="x", rotation=15)
    ax.legend(loc="upper right", ncol=4)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig09_outlier_metrics_bar.png")


def plot_classifier_roc_pr(
    clf_results: dict[str, Any],
    out_dir: Path | str | None = "figures",
) -> plt.Figure:
    """Fig 10: ROC and PR curves for all classifiers on the same axes."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    metrics_df = clf_results["metrics"].set_index("model")
    curves = clf_results["curves"]

    for name, cdata in curves.items():
        roc_auc = metrics_df.loc[name, "roc_auc"]
        pr_auc = metrics_df.loc[name, "pr_auc"]
        ls = "--" if "Baseline" in name else "-"
        axes[0].plot(cdata["fpr"], cdata["tpr"], linestyle=ls, linewidth=2, label=f"{name} (AUC={roc_auc:.3f})")
        axes[1].plot(cdata["rec_curve"], cdata["prec_curve"], linestyle=ls, linewidth=2, label=f"{name} (AP={pr_auc:.3f})")

    axes[0].plot([0, 1], [0, 1], "k:", alpha=0.5)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("Classification ROC Curves (Liked vs. Not Liked)")
    axes[0].legend(loc="lower right", fontsize=9)

    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Classification Precision-Recall Curves")
    axes[1].legend(loc="lower left", fontsize=9)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig10_classifier_roc_pr.png")


def plot_classifier_metrics_bar(
    clf_metrics: pd.DataFrame,
    out_dir: Path | str | None = "figures",
) -> plt.Figure:
    """Fig 11: Grouped bar chart of Accuracy, Precision, Recall, F1, and ROC-AUC per classifier."""
    sub = clf_metrics[~clf_metrics["model"].str.contains("Baseline", na=False)]
    melted = sub.melt(
        id_vars="model",
        value_vars=["accuracy", "precision", "recall", "f1", "roc_auc"],
        var_name="Metric",
        value_name="Score",
    )
    fig, ax = plt.subplots(figsize=(12, 5.5))
    sns.barplot(data=melted, x="model", y="Score", hue="Metric", ax=ax)
    ax.set_ylim(0, 1.0)
    ax.set_title("Classifier Performance Comparison (Test Split)")
    ax.set_xlabel("Model")
    ax.tick_params(axis="x", rotation=15)
    ax.legend(loc="upper right", ncol=5, fontsize=9)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig11_classifier_metrics_bar.png")


def plot_classifier_confusion_matrices(
    clf_results: dict[str, Any],
    out_dir: Path | str | None = "figures",
) -> plt.Figure:
    """Fig 12: Confusion matrices for the 5 trained classifiers."""
    model_names = [m for m in clf_results["metrics"]["model"] if "Baseline" not in m]
    fig, axes = plt.subplots(1, len(model_names), figsize=(4.2 * len(model_names), 4))
    if len(model_names) == 1:
        axes = [axes]

    for ax, name in zip(axes, model_names):
        cm = clf_results["curves"][name]["cm"]
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Not Liked", "Liked"],
            yticklabels=["Not Liked", "Liked"],
        )
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig12_classifier_confusion_matrices.png")


def plot_clustering_elbow_dendrogram(
    clustering_res: dict[str, Any],
    out_dir: Path | str | None = "figures",
) -> plt.Figure:
    """Fig 13: K-means Elbow (SSE), Silhouette vs k, and Ward Hierarchical Dendrogram."""
    sweep = clustering_res["sweep"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))

    axes[0].plot(sweep["k"], sweep["sse"], marker="o", linewidth=2, color="#1f77b4")
    axes[0].set_title("K-Means Elbow Method (SSE vs. k)")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Sum of Squared Errors (SSE)")

    axes[1].plot(sweep["k"], sweep["silhouette"], marker="s", linewidth=2, color="#2ca02c")
    axes[1].set_title("K-Means Silhouette Score vs. k")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")

    dendrogram(
        clustering_res["linkage_matrix"],
        truncate_mode="lastp",
        p=30,
        leaf_rotation=90,
        leaf_font_size=8,
        show_contracted=True,
        ax=axes[2],
    )
    axes[2].set_title("Hierarchical Clustering Dendrogram (Ward, Last 30 Merges)")
    axes[2].set_xlabel("Cluster Size (in parentheses)")
    axes[2].set_ylabel("Ward Distance")

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig13_clustering_elbow_dendrogram.png")


def plot_clustering_pca_heatmap(
    clustering_res: dict[str, Any],
    out_dir: Path | str | None = "figures",
) -> plt.Figure:
    """Fig 14: 2D PCA colored by cluster, 2D PCA colored by gender, and cluster genre heatmap."""
    df_u = clustering_res["clustered_users"]
    var = clustering_res["pca_explained_variance"]
    summary = clustering_res["cluster_summary"]

    fig = plt.figure(figsize=(18, 6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.35])
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])

    sns.scatterplot(
        data=df_u,
        x="pca_1",
        y="pca_2",
        hue="segment_name",
        alpha=0.55,
        s=18,
        ax=ax0,
    )
    ax0.set_title(f"2D PCA by User Segment ({var[0]*100:.1f}% + {var[1]*100:.1f}% var)")
    ax0.set_xlabel("PCA Component 1")
    ax0.set_ylabel("PCA Component 2")
    ax0.legend(loc="best", fontsize=7.5, title="Segment")

    sns.scatterplot(
        data=df_u,
        x="pca_1",
        y="pca_2",
        hue="gender",
        alpha=0.45,
        s=18,
        palette={"male": "#1f77b4", "female": "#e377c2"},
        ax=ax1,
    )
    ax1.set_title("2D PCA Colored by Gender")
    ax1.set_xlabel("PCA Component 1")
    ax1.set_ylabel("PCA Component 2")
    ax1.legend(loc="best", fontsize=8.5, title="Gender")

    genre_cols = [f"genre_share_{g}" for g in ALL_GENRES]
    heat_data = summary[genre_cols].copy()
    heat_data.columns = ALL_GENRES
    heat_data.index = [f"C{idx}: {summary.loc[idx, 'segment_name']}" for idx in heat_data.index]
    # Center relative to overall column mean so over/under-indexed genres pop clearly
    heat_centered = heat_data - heat_data.mean(axis=0)
    sns.heatmap(
        heat_centered.T,
        cmap="RdBu_r",
        center=0.0,
        annot=True,
        fmt="+.2f",
        annot_kws={"size": 7.5},
        ax=ax2,
    )
    ax2.set_title("Cluster Genre Affinity (Deviation from Average Share)")
    ax2.set_xlabel("User Cluster")
    ax2.set_ylabel("Genre")
    ax2.tick_params(axis="x", rotation=20, labelsize=8)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig14_clustering_pca_heatmap.png")


def plot_association_rules_lift(
    rules_df: pd.DataFrame,
    top_n: int = 15,
    out_dir: Path | str | None = "figures",
    palette: dict[str, Any] | None = None,
    edgecolor: str = "black",
) -> plt.Figure:
    """Fig 15: Bar chart of top rules by lift + Support vs Confidence scatter."""
    tones = palette or {}
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))

    top_rules = rules_df.head(top_n).iloc[::-1]
    axes[0].barh(top_rules["rule_str"], top_rules["lift"], color=tones.get("bars", "#1f77b4"), edgecolor=edgecolor)
    axes[0].set_title(f"Top {len(top_rules)} Association Rules Ordered by Lift")
    axes[0].set_xlabel("Lift")
    axes[0].tick_params(axis="y", labelsize=8)

    sc = axes[1].scatter(
        rules_df["support"],
        rules_df["confidence"],
        c=rules_df["lift"],
        cmap=tones.get("cmap", "plasma"),
        alpha=0.75,
        edgecolors=edgecolor,
        linewidth=0.3,
    )
    fig.colorbar(sc, ax=axes[1], label="Lift")
    axes[1].set_title("Association Rules: Support vs. Confidence (Color = Lift)")
    axes[1].set_xlabel("Support")
    axes[1].set_ylabel("Confidence")

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig15_association_rules_lift.png")


def plot_scaling_comparison(
    clf_scaling_df: pd.DataFrame,
    cluster_scaling_df: pd.DataFrame,
    out_dir: Path | str | None = "figures",
) -> plt.Figure:
    """Fig 16: Part 5.4 comparison of Unscaled vs Scaled features on Classification & Clustering."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    sns.barplot(data=clf_scaling_df, x="model", y="roc_auc", hue="scaling", ax=axes[0])
    axes[0].set_ylim(0.5, 0.9)
    axes[0].set_title("Effect of Feature Scaling on Classification (ROC-AUC)")
    axes[0].set_xlabel("Classifier")
    axes[0].set_ylabel("ROC-AUC")
    axes[0].legend(title="Feature Scaling")

    sns.barplot(data=cluster_scaling_df, x="scaling", y="silhouette", color="#2ca02c", ax=axes[1])
    axes[1].set_title("Effect of Feature Scaling on K-Means Clustering (Silhouette)")
    axes[1].set_xlabel("Scaling Method")
    axes[1].set_ylabel("Silhouette Score")
    for p in axes[1].patches:
        axes[1].text(p.get_x() + p.get_width() / 2, p.get_height(), f"{p.get_height():.3f}", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig16_scaling_comparison.png")


def plot_recommender_evaluation(
    rec_eval_df: pd.DataFrame,
    out_dir: Path | str | None = "figures",
) -> plt.Figure:
    """Fig 17: Recommender Precision@10 and Hit-Rate@10 across baseline and hybrid stages."""
    melted = rec_eval_df.melt(
        id_vars="strategy",
        value_vars=["precision_at_10", "hit_rate_at_10"],
        var_name="Metric",
        value_name="Score",
    )
    fig, ax = plt.subplots(figsize=(11, 5.5))
    sns.barplot(data=melted, x="strategy", y="Score", hue="Metric", ax=ax)
    ax.set_title("Temporal Hold-Out Evaluation: Popularity Baseline vs. Hybrid Recommender")
    ax.set_xlabel("Recommendation Strategy")
    ax.set_ylabel("Score")
    ax.tick_params(axis="x", rotation=12)
    for p in ax.patches:
        if p.get_height() > 0:
            ax.text(p.get_x() + p.get_width() / 2, p.get_height(), f"{p.get_height():.3f}", ha="center", va="bottom", fontsize=8.5)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig17_recommender_evaluation.png")
