"""End-to-end verification pipeline for CineMine (MovieLens 1M).

Runs preprocessing, Part 3 visualizations, all 4 modeling families, Part 5 comparisons,
scaling effects, and the hybrid recommender, saving all 17 figures to figures/ and a
JSON summary of verified metrics to outputs/results_summary.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.association import mine_association_rules
from src.classification import (
    compare_scaling_classifiers,
    prepare_classification_data,
    run_classification_suite,
)
from src.clustering import run_clustering_comparison
from src.outliers import (
    analyze_real_outliers,
    evaluate_outlier_methods,
    inject_synthetic_bots,
)
from src.plots import (
    plot_anomaly_score_plot,
    plot_association_rules_lift,
    plot_bar_charts,
    plot_boxplots_before_after,
    plot_classifier_confusion_matrices,
    plot_classifier_metrics_bar,
    plot_classifier_roc_pr,
    plot_clustering_elbow_dendrogram,
    plot_clustering_pca_heatmap,
    plot_histograms_and_qq,
    plot_outlier_metrics_bar,
    plot_outlier_roc_pr,
    plot_pie_charts,
    plot_recommender_evaluation,
    plot_scaling_comparison,
    plot_scatter_bubble_anomalies,
    plot_time_series_control_limits,
)
from src.preprocessing import build_basket_matrix, clean_and_preprocess, load_raw_data
from src.recommender import HybridRecommender, evaluate_recommender


def main() -> None:
    root = Path(__file__).resolve().parent
    fig_dir = root / "figures"
    out_dir = root / "outputs"
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== 1. Loading & Preprocessing MovieLens 1M ===")
    ratings_raw, users_raw, movies_raw = load_raw_data(root / "data" / "ml-1m")
    prep = clean_and_preprocess(ratings_raw, users_raw, movies_raw)
    ratings_clean = prep["ratings_clean"]
    user_profiles = prep["user_profiles"]
    movies_clean = prep["movies_clean"]
    movie_profiles = prep["movie_profiles"]
    audit = prep["audit"]

    print(f"Raw shapes: {audit['raw_shapes']}")
    print(f"Clean shapes: {audit['clean_shapes']}")
    print(f"Unrated movies imputed via median: {audit['unrated_movies_count']}")
    print(f"Duplicates: {audit['duplicates']}")
    print(f"String normalization: {audit['string_normalization']}")

    print("\n=== 2. Exploratory Visualizations (Part 3) ===")
    plt.close(plot_time_series_control_limits(ratings_clean, fig_dir))
    plt.close(plot_bar_charts(ratings_clean, fig_dir))
    plt.close(plot_histograms_and_qq(user_profiles, movie_profiles, fig_dir))
    plt.close(plot_pie_charts(ratings_clean, fig_dir))
    plt.close(
        plot_boxplots_before_after(
            prep["pre_cleaning_numeric"], prep["post_cleaning_numeric"], fig_dir
        )
    )

    print("\n=== 3. Outlier Detection (Part 4.1) ===")
    df_with_bots = inject_synthetic_bots(user_profiles, n_per_type=20, random_state=42)
    outlier_eval = evaluate_outlier_methods(df_with_bots)
    real_outliers = analyze_real_outliers(user_profiles)

    print("Outlier benchmark (60 injected bots vs 6,040 real users):")
    print(outlier_eval["metrics"].to_string(index=False))
    print("\nReal-user outlier summary (no bots):")
    print(real_outliers["summary"].to_string(index=False))

    plt.close(plot_scatter_bubble_anomalies(outlier_eval["scored_df"], fig_dir))
    plt.close(
        plot_anomaly_score_plot(
            real_outliers["scored_real_users"],
            z_thresh=3.0,
            mahal_thresh=real_outliers["mahalanobis_threshold"],
            out_dir=fig_dir,
        )
    )
    plt.close(plot_outlier_roc_pr(outlier_eval, fig_dir))
    plt.close(plot_outlier_metrics_bar(outlier_eval["metrics"], fig_dir))

    print("\n=== 4. Classification (Part 4.2) ===")
    X_train, X_test, y_train, y_test = prepare_classification_data(
        ratings_clean, sample_size=None, test_size=0.2, random_state=42
    )
    clf_res = run_classification_suite(X_train, X_test, y_train, y_test, cv_folds=3, random_state=42)
    print(clf_res["metrics"].to_string(index=False))

    clf_scaling_df = compare_scaling_classifiers(X_train, X_test, y_train, y_test, random_state=42)
    print("\nClassification scaling comparison (Part 5.4):")
    print(clf_scaling_df.to_string(index=False))

    plt.close(plot_classifier_roc_pr(clf_res, fig_dir))
    plt.close(plot_classifier_metrics_bar(clf_res["metrics"], fig_dir))
    plt.close(plot_classifier_confusion_matrices(clf_res, fig_dir))

    print("\n=== 5. Clustering (Part 4.3) ===")
    clust_res = run_clustering_comparison(user_profiles, k_opt=5, random_state=42)
    print("K-Means vs Hierarchical (k=5):")
    print(clust_res["method_comparison"].to_string(index=False))
    print(f"Adjusted Rand Index (K-Means vs Hierarchical): {clust_res['ari_kmeans_vs_hier']:.4f}")
    print("\nCluster profiles:")
    print(
        clust_res["cluster_summary"][["user_count", "user_pct", "mean_rating", "n_ratings", "segment_name"]]
        .round(3)
        .to_string()
    )
    print("\nClustering scaling comparison (Part 5.4):")
    print(clust_res["scaling_comparison"].to_string(index=False))

    plt.close(plot_clustering_elbow_dendrogram(clust_res, fig_dir))
    plt.close(plot_clustering_pca_heatmap(clust_res, fig_dir))
    plt.close(plot_scaling_comparison(clf_scaling_df, clust_res["scaling_comparison"], fig_dir))

    print("\n=== 6. Association Rules / Apriori (Part 4.4) ===")
    basket_df = build_basket_matrix(ratings_clean, movies_clean, top_n=300, min_rating=4)
    assoc_res = mine_association_rules(basket_df, min_support=0.10, min_confidence=0.50, max_len=3)
    rules_df = assoc_res["rules"]
    print(
        f"Basket shape: {basket_df.shape}, min_support={assoc_res['used_min_support']}, "
        f"frequent_itemsets={len(assoc_res['frequent_itemsets'])}, rules={len(rules_df)}, "
        f"runtime={assoc_res['runtime_seconds']}s"
    )
    print("Top 10 rules by lift:")
    print(rules_df[["rule_str", "support", "confidence", "lift"]].head(10).round(4).to_string(index=False))

    plt.close(plot_association_rules_lift(rules_df, top_n=15, out_dir=fig_dir))

    print("\n=== 7. Hybrid Recommender & Temporal Evaluation (Part 4.5) ===")
    best_clf_name = str(
        clf_res["metrics"].loc[~clf_res["metrics"]["model"].str.contains("Baseline"), "model"].iloc[0]
    )
    best_clf_pipe = clf_res["pipelines"][best_clf_name]
    rec = HybridRecommender(
        ratings_clean=ratings_clean,
        movies_clean=movies_clean,
        clustered_users=clust_res["clustered_users"],
        rules_df=rules_df,
        clf_pipeline=best_clf_pipe,
    )
    sample_user_recs = rec.recommend_for_user(user_id=1, n=5)
    cold_start_recs = rec.recommend_from_favorites(
        ["Star Wars: Episode IV - A New Hope (1977)", "The Matrix (1999)", "Raiders of the Lost Ark (1981)"],
        n=5,
    )
    print(f"Sample User 1 Top 5 (best classifier={best_clf_name}):")
    print(sample_user_recs[["title", "hybrid_score", "p_like", "source"]].to_string(index=False))
    print("\nCold-Start Top 5:")
    print(cold_start_recs[["title", "hybrid_score", "p_like", "source"]].to_string(index=False))

    rec_eval_df = evaluate_recommender(
        ratings_clean=ratings_clean,
        movies_clean=movies_clean,
        clustered_users=clust_res["clustered_users"],
        rules_df=rules_df,
        clf_pipeline=best_clf_pipe,
        n_users=300,
        k=10,
        random_state=42,
    )
    print("\nRecommender Temporal Hold-Out Evaluation:")
    print(rec_eval_df.to_string(index=False))
    plt.close(plot_recommender_evaluation(rec_eval_df, fig_dir))

    # Persist verified results JSON for notebook & report grounding
    summary_payload: dict[str, Any] = {
        "audit": {
            "raw_shapes": audit["raw_shapes"],
            "clean_shapes": audit["clean_shapes"],
            "string_normalization": audit["string_normalization"],
            "duplicates": audit["duplicates"],
            "error_filtering": audit["error_filtering"],
            "unrated_movies_count": audit["unrated_movies_count"],
            "imputation_medians": audit["imputation_medians"],
        },
        "target_distribution": {
            "total_ratings": int(len(ratings_clean)),
            "liked_count": int((ratings_clean["liked"] == 1).sum()),
            "liked_pct": round(float(ratings_clean["liked"].mean() * 100.0), 2),
            "star_counts": {int(k): int(v) for k, v in ratings_clean["rating"].value_counts().sort_index().items()},
        },
        "outliers_bot_benchmark": outlier_eval["metrics"].round(4).to_dict(orient="records"),
        "outliers_real_users": real_outliers["summary"].to_dict(orient="records"),
        "classification": clf_res["metrics"].round(4).to_dict(orient="records"),
        "classification_scaling": clf_scaling_df.round(4).to_dict(orient="records"),
        "clustering_sweep": clust_res["sweep"].round(4).to_dict(orient="records"),
        "clustering_comparison": clust_res["method_comparison"].round(4).to_dict(orient="records"),
        "clustering_ari": round(clust_res["ari_kmeans_vs_hier"], 4),
        "clustering_scaling": clust_res["scaling_comparison"].round(4).to_dict(orient="records"),
        "cluster_profiles": clust_res["cluster_summary"][
            ["user_count", "user_pct", "mean_rating", "n_ratings", "segment_name"]
        ].round(3).reset_index().to_dict(orient="records"),
        "pca_explained_variance": [round(v, 4) for v in clust_res["pca_explained_variance"]],
        "association": {
            "basket_shape": list(basket_df.shape),
            "used_min_support": assoc_res["used_min_support"],
            "min_confidence": assoc_res["min_confidence"],
            "n_frequent_itemsets": int(len(assoc_res["frequent_itemsets"])),
            "n_rules": int(len(rules_df)),
            "runtime_seconds": assoc_res["runtime_seconds"],
            "top_10_rules": rules_df[["rule_str", "support", "confidence", "lift"]]
            .head(10)
            .round(4)
            .to_dict(orient="records"),
        },
        "best_classifier": best_clf_name,
        "recommender_eval": rec_eval_df.to_dict(orient="records"),
        "sample_user_1_recs": sample_user_recs.to_dict(orient="records"),
        "cold_start_recs": cold_start_recs.to_dict(orient="records"),
        "figures": sorted([p.name for p in fig_dir.glob("*.png")]),
    }

    with (out_dir / "results_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary_payload, fh, indent=2)

    print(f"\n=== Pipeline complete! Saved {len(summary_payload['figures'])} figures and outputs/results_summary.json ===")


if __name__ == "__main__":
    main()
