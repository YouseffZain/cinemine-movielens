"""Generate the 4-section CineMine PDF report using HTML/CSS + headless Google Chrome."""

from __future__ import annotations

import html
import json
import subprocess
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
SUMMARY_PATH = PROJECT_ROOT / "outputs" / "results_summary.json"
FIG_DIR = PROJECT_ROOT / "figures"
REPORT_DIR = PROJECT_ROOT / "report"
CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

SOURCE_FILES = [
    ("download_data.py", "Dataset Downloader (MovieLens 1M)"),
    ("src/preprocessing.py", "Data Cleaning, Imputation, Scaling, Encoding & Basket Matrix"),
    ("src/outliers.py", "Outlier Detection Methods & Synthetic Bot Benchmark"),
    ("src/classification.py", "Leakage-Free OOF Feature Encoder, SVD & Classifiers"),
    ("src/clustering.py", "K-Means, Hierarchical Ward, PCA & Scaling Evaluation"),
    ("src/association.py", "Apriori Frequent Itemsets & Association Rules"),
    ("src/recommender.py", "Hybrid Recommender & Temporal Hold-Out Evaluation"),
    ("app.py", "Interactive Streamlit GUI Application"),
]

FIGURES_META = [
    ("fig01_time_series_control_limits.png", "Figure 1: Weekly rating volume and mean rating (2000–2003) with 4-week rolling mean and ±3σ control limits."),
    ("fig02_bar_charts.png", "Figure 2: Binary target class counts (Liked vs. Not Liked), Top 10 most-rated movies, and total ratings per genre."),
    ("fig03_histograms_and_qq.png", "Figure 3: Histograms for user rating count, user mean rating, movie release year, and Q-Q plot of user mean rating vs. Normal."),
    ("fig04_pie_chart.png", "Figure 4: Share of star ratings (1–5 stars) and binary target class share."),
    ("fig05_boxplots_before_after.png", "Figure 5: Box plots of key numeric features before and after error cleaning (legitimate heavy raters preserved)."),
    ("fig06_scatter_bubble_anomalies.png", "Figure 6: User behavior bubble plot (volume vs. mean rating, bubble size = ratings/day) showing real users and injected bots."),
    ("fig07_anomaly_score_plot.png", "Figure 7: Anomaly score distributions (Max |Z-Score| and Mahalanobis Distance) on real users with threshold lines."),
    ("fig08_outlier_roc_pr.png", "Figure 8: ROC and Precision-Recall curves for all five outlier detection methods on the 60-bot benchmark."),
    ("fig09_outlier_metrics_bar.png", "Figure 9: Grouped bar chart comparing Precision, Recall, F1-Score, and ROC-AUC across outlier detection methods."),
    ("fig10_classifier_roc_pr.png", "Figure 10: ROC and Precision-Recall curves for all five classifiers and Majority Baseline on the full 1M dataset."),
    ("fig11_classifier_metrics_bar.png", "Figure 11: Grouped bar chart comparing Accuracy, Precision, Recall, F1-Score, and ROC-AUC across classifiers."),
    ("fig12_classifier_confusion_matrices.png", "Figure 12: Confusion matrices for the five trained classifiers on the 200,042-rating held-out test split."),
    ("fig13_clustering_elbow_dendrogram.png", "Figure 13: K-Means Elbow (SSE vs. k), Silhouette score vs. k, and Ward hierarchical dendrogram (last 30 merges)."),
    ("fig14_clustering_pca_heatmap.png", "Figure 14: 2D PCA user scatter colored by taste segment and gender, alongside cluster genre-affinity heatmap."),
    ("fig15_association_rules_lift.png", "Figure 15: Top 15 Apriori association rules ordered by Lift and Support vs. Confidence scatter colored by Lift."),
    ("fig16_scaling_comparison.png", "Figure 16: Part 5.4 scaling impact comparison (Unscaled vs. StandardScaler / MinMaxScaler) for Classification and Clustering."),
    ("fig17_recommender_evaluation.png", "Figure 17: Temporal hold-out evaluation (294 users) comparing Popularity Baseline, Cluster-Only, Apriori+Cluster, and Full Hybrid."),
]

GUI_META = [
    ("gui_01_data.png", "Figure 18: Streamlit GUI — Data Loader & Exploratory Overview page."),
    ("gui_02_outliers.png", "Figure 19: Streamlit GUI — Outlier Detection page with live metrics, score histogram, bubble plot, and ROC/PR curves."),
    ("gui_03_recommender.png", "Figure 20: Streamlit GUI — Hybrid Movie Recommender page with user profile summary and ranked recommendations table."),
]


def _table_html(headers: list[str], rows: list[list[Any]]) -> str:
    th = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    trs = []
    for r in rows:
        tds = "".join(f"<td>{html.escape(str(cell))}</td>" for cell in r)
        trs.append(f"<tr>{tds}</tr>")
    return f"<table><thead><tr>{th}</tr></thead><tbody>{''.join(trs)}</tbody></table>"


def _build_html(summary: dict[str, Any]) -> str:
    audit = summary["audit"]
    td = summary["target_distribution"]

    # Tables for Section 4
    outlier_tbl = _table_html(
        ["Method", "Threshold", "Flagged", "TP", "FP", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"],
        [
            [
                r["method"], r["threshold"], r["flagged_count"], r["true_positives"], r["false_positives"],
                f"{r['accuracy']:.4f}", f"{r['precision']:.4f}", f"{r['recall']:.4f}", f"{r['f1']:.4f}",
                f"{r['roc_auc']:.4f}", f"{r['pr_auc']:.4f}",
            ]
            for r in summary["outliers_bot_benchmark"]
        ],
    )

    real_out_tbl = _table_html(
        ["Method", "Threshold", "Real Users Flagged", "Flagged %"],
        [
            [r["method"], r["threshold"], r["flagged_users"], f"{r['flagged_pct']:.2f}%"]
            for r in summary["outliers_real_users"]
        ],
    )

    clf_tbl = _table_html(
        ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "CV AUC (mean ± std)", "Fit (s)"],
        [
            [
                r["model"], f"{r['accuracy']:.4f}", f"{r['precision']:.4f}", f"{r['recall']:.4f}",
                f"{r['f1']:.4f}", f"{r['roc_auc']:.4f}", f"{r['pr_auc']:.4f}",
                f"{r['cv_roc_auc_mean']:.4f} ± {r['cv_roc_auc_std']:.4f}", f"{r['fit_seconds']:.2f}",
            ]
            for r in summary["classification"]
        ],
    )

    clust_comp_tbl = _table_html(
        ["Method", "SSE (Within-Cluster)", "Silhouette Score"],
        [
            [r["method"], f"{r['sse']:,.2f}", f"{r['silhouette']:.4f}"]
            for r in summary["clustering_comparison"]
        ],
    )

    clust_prof_tbl = _table_html(
        ["Cluster", "Segment Name", "Users", "Share %", "Mean Rating", "Mean # Ratings"],
        [
            [
                r["cluster_kmeans"], r["segment_name"], f"{int(r['user_count']):,}",
                f"{r['user_pct']:.2f}%", f"{r['mean_rating']:.3f}", f"{r['n_ratings']:.1f}",
            ]
            for r in summary["cluster_profiles"]
        ],
    )

    rules_tbl = _table_html(
        ["Rule (Antecedent → Consequent)", "Support", "Confidence", "Lift"],
        [
            [r["rule_str"], f"{r['support']:.4f}", f"{r['confidence']:.4f}", f"{r['lift']:.4f}"]
            for r in summary["association"]["top_10_rules"]
        ],
    )

    clf_scale_tbl = _table_html(
        ["Classifier", "Scaling", "Accuracy", "F1-Score", "ROC-AUC"],
        [
            [r["model"], r["scaling"], f"{r['accuracy']:.4f}", f"{r['f1']:.4f}", f"{r['roc_auc']:.4f}"]
            for r in summary["classification_scaling"]
        ],
    )

    clust_scale_tbl = _table_html(
        ["Method", "Scaling", "SSE (Own Space)", "Silhouette Score"],
        [
            [r["method"], r["scaling"], f"{r['sse_own_space']:,.2f}", f"{r['silhouette']:.4f}"]
            for r in summary["clustering_scaling"]
        ],
    )

    rec_tbl = _table_html(
        ["Strategy", "Precision@10", "Hit-Rate@10", "Eval Users"],
        [
            [r["strategy"], f"{r['precision_at_10']:.4f}", f"{r['hit_rate_at_10']:.4f}", r["n_eval_users"]]
            for r in summary["recommender_eval"]
        ],
    )

    # Section 3 Source Code blocks
    code_sections = []
    for rel_path, desc in SOURCE_FILES:
        fpath = PROJECT_ROOT / rel_path
        src_text = fpath.read_text(encoding="utf-8") if fpath.exists() else f"# File not found: {rel_path}"
        code_sections.append(
            f"""
            <div class="code-block-wrap">
              <h3>{html.escape(rel_path)} <span class="file-desc">— {html.escape(desc)}</span></h3>
              <pre><code>{html.escape(src_text)}</code></pre>
            </div>
            """
        )

    # Section 4 Figures HTML
    fig_blocks = []
    for fname, caption in FIGURES_META:
        fpath = FIG_DIR / fname
        if fpath.exists():
            fig_blocks.append(
                f"""
                <figure class="report-fig">
                  <img src="{fpath.as_uri()}" alt="{html.escape(caption)}" />
                  <figcaption>{html.escape(caption)}</figcaption>
                </figure>
                """
            )

    gui_blocks = []
    for fname, caption in GUI_META:
        fpath = FIG_DIR / fname
        if fpath.exists():
            gui_blocks.append(
                f"""
                <figure class="report-fig">
                  <img src="{fpath.as_uri()}" alt="{html.escape(caption)}" />
                  <figcaption>{html.escape(caption)}</figcaption>
                </figure>
                """
            )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>CineMine — Data Mining Project Report</title>
<style>
  @page {{
    size: A4;
    margin: 16mm 14mm 16mm 14mm;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    color: #1c2434;
    line-height: 1.48;
    font-size: 9.8pt;
    margin: 0;
  }}
  .cover {{
    min-height: 255mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    padding: 36px 28px;
    background: linear-gradient(155deg, #0f2547 0%, #1d4279 58%, #285d9c 100%);
    color: #ffffff;
    border-radius: 10px;
    page-break-after: always;
  }}
  .cover-tag {{
    display: inline-block;
    padding: 5px 12px;
    border: 1px solid rgba(255,255,255,0.35);
    border-radius: 20px;
    font-size: 9pt;
    letter-spacing: 0.08em;
    text-transform: uppercase;
  }}
  .cover h1 {{
    font-size: 31pt;
    line-height: 1.15;
    margin: 18px 0 12px 0;
  }}
  .cover .subtitle {{
    font-size: 13pt;
    color: #dce9ff;
    max-width: 90%;
  }}
  .team-card {{
    background: rgba(255,255,255,0.11);
    border: 1px solid rgba(255,255,255,0.22);
    border-radius: 10px;
    padding: 18px 22px;
    margin-top: 22px;
  }}
  .team-card h3 {{
    margin: 0 0 10px 0;
    font-size: 10pt;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #b7d3ff;
  }}
  .team-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px 24px;
    font-size: 12pt;
    font-weight: 600;
  }}
  .cover-meta {{
    font-size: 9pt;
    color: #d6e4ff;
    border-top: 1px solid rgba(255,255,255,0.25);
    padding-top: 12px;
  }}
  .page-break {{ page-break-before: always; }}
  h2.section-title {{
    font-size: 16pt;
    color: #0f2547;
    border-bottom: 2.5px solid #1d4279;
    padding-bottom: 5px;
    margin: 0 0 12px 0;
  }}
  h3 {{
    font-size: 11.2pt;
    color: #1d4279;
    margin: 14px 0 6px 0;
  }}
  p {{ margin: 5px 0 8px 0; }}
  ul {{ margin: 4px 0 10px 18px; padding: 0; }}
  li {{ margin-bottom: 4px; }}
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin: 12px 0 16px 0;
  }}
  .kpi {{
    background: #f2f6fc;
    border: 1px solid #d4e0f2;
    border-radius: 8px;
    padding: 10px 12px;
    text-align: center;
  }}
  .kpi .val {{ font-size: 14.5pt; font-weight: 700; color: #0f2547; }}
  .kpi .lbl {{ font-size: 7.8pt; color: #4b5b75; text-transform: uppercase; letter-spacing: 0.04em; margin-top: 2px; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 6px 0 14px 0;
    font-size: 8.1pt;
    break-inside: avoid;
  }}
  th {{
    background: #1d4279;
    color: #ffffff;
    font-weight: 600;
    text-align: left;
    padding: 5px 6px;
    border: 1px solid #16335e;
  }}
  td {{
    padding: 4.5px 6px;
    border: 1px solid #d8e0ec;
    vertical-align: top;
  }}
  tbody tr:nth-child(even) {{ background: #f8fafd; }}
  .code-block-wrap {{
    margin-bottom: 14px;
  }}
  .file-desc {{
    font-weight: 400;
    font-size: 9pt;
    color: #55657f;
  }}
  pre {{
    background: #f6f8fa;
    border: 1px solid #d9e0ea;
    border-left: 3px solid #1d4279;
    border-radius: 4px;
    padding: 8px 10px;
    font-family: "SFMono-Regular", Menlo, Monaco, Consolas, monospace;
    font-size: 6.2pt;
    line-height: 1.28;
    white-space: pre-wrap;
    word-break: break-word;
    margin: 4px 0 10px 0;
  }}
  .report-fig {{
    margin: 8px 0 14px 0;
    padding: 6px;
    border: 1px solid #e1e7f0;
    border-radius: 6px;
    background: #ffffff;
    break-inside: avoid;
    text-align: center;
  }}
  .report-fig img {{
    max-width: 100%;
    max-height: 112mm;
    object-fit: contain;
  }}
  figcaption {{
    font-size: 8.1pt;
    color: #46556e;
    margin-top: 5px;
    text-align: left;
  }}
  .sec2 {{ font-size: 9.0pt; line-height: 1.38; }}
  .sec2 li {{ margin-bottom: 2.5px; }}
  .sec2 h3 {{ margin: 10px 0 4px 0; }}
  .note-box {{
    background: #eef4ff;
    border-left: 4px solid #1d4279;
    padding: 8px 12px;
    border-radius: 4px;
    margin: 8px 0 12px 0;
    font-size: 9pt;
  }}
</style>
</head>
<body>

<!-- COVER PAGE -->
<div class="cover">
  <div>
    <span class="cover-tag">Data Mining Project Report</span>
    <h1>CineMine</h1>
    <div class="subtitle">Mining MovieLens 1M to Recommend Movies, Segment Audiences, and Detect Suspicious Raters</div>
  </div>
  <div>
    <div class="team-card">
      <h3>Project Team</h3>
      <div class="team-grid">
        <div>Youssef Zein</div>
        <div>Hady Hesham</div>
        <div>Mohammed Sherif</div>
        <div>Mohammed Saber</div>
      </div>
    </div>
    <div class="cover-meta" style="margin-top:20px;">
      <strong>Dataset:</strong> GroupLens MovieLens 1M (1,000,209 ratings • 6,040 users • 3,883 movies • 2000–2003)<br/>
      <strong>Techniques:</strong> Outlier Detection • Classification • Clustering • Association Rules (Apriori) • Hybrid Recommender • Streamlit GUI<br/>
      <strong>License Note:</strong> Raw MovieLens files are downloaded via <code>download_data.py</code> from grouplens.org in compliance with redistribution terms.
    </div>
  </div>
</div>

<!-- SECTION 1 -->
<section>
  <h2 class="section-title">Section 1: Problem Domain and Objectives</h2>
  <p><strong>Problem Domain:</strong> Entertainment and streaming platform analytics. Modern streaming platforms rely on accurate recommendations and trustworthy user feedback to drive viewer retention, reduce churn, and curate genre-targeted catalogs.</p>
  <p><strong>Business & Real-World Objectives:</strong></p>
  <ul>
    <li><strong>Personalized Recommendations:</strong> Predict which unseen movies a viewer will enjoy and explain <em>why</em> each title was recommended (rather than returning an opaque black-box score).</li>
    <li><strong>Audience Segmentation:</strong> Group viewers by genre affinity and rating behavior to guide marketing campaigns, homepage rows, and cold-start onboarding for new accounts.</li>
    <li><strong>Integrity & Anomaly Detection:</strong> Identify bot bursts, review-bombing accounts, and 5-star spam profiles before they distort ratings and recommendations.</li>
  </ul>
  <p><strong>Why All Four Core Data Mining Techniques Fit Together:</strong> Rather than relying on a single collaborative filter, CineMine composes all four required data mining families over the real <strong>MovieLens 1M</strong> dataset (<code>1,000,209</code> ratings, <code>6,040</code> users, <code>3,883</code> movies, with timestamps, demographics, and 18 genres):</p>
  <ul>
    <li><strong>Outlier Detection</strong> (Std-Dev, IQR, RMS Z-Score, Mahalanobis, Isolation Forest) audits user-level behavioral profiles (<code>n_ratings</code>, <code>mean_rating</code>, <code>std_rating</code>, <code>active_days</code>, <code>ratings_per_day</code>, <code>pct_5_star</code>).</li>
    <li><strong>Classification</strong> (<code>HistGradientBoosting</code>, Logistic Regression, Random Forest, Decision Tree, Gaussian Naive Bayes) predicts binary <code>liked = 1</code> (<code>rating &ge; 4</code>) to re-rank candidate recommendations using leak-free historical statistics and latent SVD factors.</li>
    <li><strong>Clustering</strong> (K-Means &amp; Hierarchical Ward) segments the 6,040 users into distinct taste personas and supplies Bayesian-weighted fallback recommendations for cold-start users.</li>
    <li><strong>Association Rules</strong> (Apriori) mines interpretable co-liking rules (<em>&ldquo;people who liked X also liked Y&rdquo;</em>) on a one-hot movie basket table, ranked by lift and confidence.</li>
  </ul>

  <div class="kpi-row">
    <div class="kpi"><div class="val">1,000,209</div><div class="lbl">MovieLens 1M Ratings</div></div>
    <div class="kpi"><div class="val">0.9975</div><div class="lbl">Best Outlier ROC-AUC</div></div>
    <div class="kpi"><div class="val">73.95%</div><div class="lbl">Top Classifier Accuracy</div></div>
    <div class="kpi"><div class="val">2.15&times;</div><div class="lbl">Precision@10 vs Baseline</div></div>
  </div>
</section>

<!-- SECTION 2 -->
<section class="page-break sec2">
  <h2 class="section-title">Section 2: Project Steps Summary</h2>

  <h3>2.1 Data Cleaning and Preprocessing</h3>
  <ul>
    <li><strong>Raw Audit & Missingness:</strong> Loaded <code>ratings.dat</code> (<code>1,000,209 &times; 4</code>), <code>users.dat</code> (<code>6,040 &times; 5</code>), and <code>movies.dat</code> (<code>3,883 &times; 3</code>) using <code>ISO-8859-1</code> encoding. Raw missingness was <code>0</code> in all three tables. After left-joining movie metadata with aggregated rating stats, <strong>{audit['unrated_movies_count']}</strong> unrated movies exhibited genuine <code>NaN</code> values in <code>n_ratings</code>, <code>mean_rating</code>, and <code>std_rating</code>; these skewed columns were imputed via <code>SimpleImputer(strategy="median")</code> (medians: <code>n_ratings = {audit['imputation_medians']['n_ratings']}</code>, <code>mean_rating = {audit['imputation_medians']['mean_rating']:.3f}</code>, <code>year = {int(audit['imputation_medians']['year'])}</code>). Categorical columns use <code>SimpleImputer(strategy="most_frequent")</code>.</li>
    <li><strong>Whitespace & Category Normalization:</strong> Stripped whitespace across string fields, unified gender (<code>M</code>/<code>F</code> &rarr; <code>male</code>/<code>female</code>: {audit['string_normalization']['gender_values_after']['male']:,} male, {audit['string_normalization']['gender_values_after']['female']:,} female), mapped numeric age/occupation codes to readable labels, normalized <strong>{audit['string_normalization']['non_5_digit_zip_codes']}</strong> non-5-digit zip codes, and moved trailing articles (<em>&ldquo;Matrix, The (1999)&rdquo;</em> &rarr; <em>&ldquo;The Matrix&rdquo;</em>) for <strong>{audit['string_normalization']['trailing_article_titles_fixed']}</strong> movie titles.</li>
    <li><strong>Irrelevant Variables & Duplicates:</strong> Dropped <code>zip_code</code> (and helper columns <code>zip_prefix</code>, <code>gender_raw</code>) plus checked automatically for constant columns (<code>0</code> found). Checked <code>duplicated()</code> across all tables and <code>(user_id, movie_id)</code> pairs: <strong>0 duplicates found</strong>.</li>
    <li><strong>Outlier Treatment (Errors Only):</strong> Verified ratings lie in <code>[1, 5]</code>, timestamps in <code>2000–2003</code>, and release years in <code>1900–2003</code> (<code>0</code> impossible errors dropped). Valid heavy/extreme raters were intentionally preserved for Part 4.1 anomaly detection and visualized in before/after box plots.</li>
    <li><strong>Logical Arrangement, Encoding & Scaling:</strong> Built tidy tables indexed by <code>user_id</code> (<code>6,040 &times; 32</code>) and <code>movie_id</code> (<code>3,883 &times; 27</code>), applied <code>OneHotEncoder</code> via <code>ColumnTransformer</code> to demographics, multi-hot encoded the 18 genres, constructed a boolean one-hot basket table (<code>6,032 &times; 300</code> liked top-300 movies) for Apriori, and generated both unscaled and <code>StandardScaler</code>/<code>MinMaxScaler</code> feature versions.</li>
  </ul>

  <h3>2.2 Exploratory Visualizations & Modeling Methodology</h3>
  <ul>
    <li><strong>Part 3 Visualizations:</strong> Implemented all required plot types—weekly time-series with 4-week rolling mean and &plusmn;3&sigma; control limits, bar charts (target counts, top-10 movies, genre counts), histograms plus Q-Q plot of user mean rating, star/target pie charts, before/after box plots, volume vs. mean-rating bubble scatter colored by anomaly flag, and anomaly score histograms with vertical thresholds.</li>
    <li><strong>4.1 Outlier Detection:</strong> Evaluated Std-Dev (<code>3&sigma;</code>), IQR (<code>1.5&times;</code>), Multivariate RMS Z-Score (<code>2.5</code>), Mahalanobis Distance (<code>&chi;&sup2;<sub>0.99</sub> = 4.10</code>), and Isolation Forest on a copy of <code>user_profiles</code> augmented with 60 clearly labeled synthetic bots (20 5-star spam, 20 1-star bomb, 20 high-velocity scrapers) to produce ground-truth ROC/PR curves. Isolation Forest led (<code>ROC-AUC = 0.9975</code>, <code>PR-AUC = 0.8132</code>, <code>F1 = 0.6974</code>). IQR flagged 32.68% of real users because user activity counts are heavily right-skewed.</li>
    <li><strong>4.2 Classification (Full 1M Dataset):</strong> Target <code>liked = 1</code> for <code>rating &ge; 4</code> ({td['liked_pct']:.2f}% positive, {td['liked_count']:,}/{td['total_ratings']:,}). An initial 100k-row baseline with 4 simple stats plateaued at <code>70.4%</code> accuracy (<code>0.761</code> AUC). Scaling to all <code>1,000,209</code> ratings (<code>800,167</code> train / <code>200,042</code> test) and engineering <strong>5-fold out-of-fold</strong> smoothed user/movie biases, rating std-devs, activity counts, user&times;genre residual affinity, and a 20-factor residual <code>TruncatedSVD</code> dot product boosted <strong>HistGradientBoosting</strong> to <strong><code>73.95%</code> accuracy, <code>F1 = 0.7851</code>, <code>ROC-AUC = 0.8123</code>, and <code>PR-AUC = 0.8450</code></strong> with zero target leakage.</li>
    <li><strong>4.3 Clustering:</strong> Compared K-Means (<code>k = 2..10</code>) and Hierarchical Ward linkage on standardized genre shares, <code>mean_rating</code>, and <code>log1p(n_ratings)</code>. At <code>k = 5</code>, K-Means achieved lower SSE (<code>86,634.71</code> vs. <code>93,691.12</code>) and higher Silhouette (<code>0.1076</code> vs. <code>0.0736</code>), uncovering 5 clear segments (<em>Drama/Romance</em>, <em>Children&rsquo;s/Animation</em>, <em>Action/Sci-Fi</em>, <em>Thriller/Crime</em>, <em>Comedy/Horror</em>).</li>
    <li><strong>4.4 Association Rules:</strong> Apriori (<code>min_support = 0.10</code>, <code>min_confidence = 0.50</code>, <code>max_len = 3</code>) extracted <strong>{summary['association']['n_frequent_itemsets']:,}</strong> frequent itemsets and <strong>{summary['association']['n_rules']:,}</strong> rules in {summary['association']['runtime_seconds']}s.</li>
    <li><strong>4.5 Hybrid Recommender & GUI:</strong> Combined Apriori rules (inverted-index lookup), K-Means cluster Bayesian-weighted fallback, and <code>HistGradientBoosting</code> <code>P(like)</code> re-ranking inside <code>HybridRecommender</code>, supporting both existing users and cold-start favorites. On chronological hold-out (<code>294</code> users), <code>Precision@10</code> more than doubled over the Popularity Baseline (<code>0.0350</code> vs. <code>0.0163</code>) and <code>Hit-Rate@10</code> jumped +86% (<code>0.2347</code> vs. <code>0.1259</code>). All modules are wrapped in a 6-page Streamlit app (<code>app.py</code>) supporting custom CSV uploads.</li>
  </ul>
  <div class="note-box">
    <strong>Part 5.4 Key Finding (Effect of Feature Scaling):</strong> On the 100k scaling benchmark, distance-based <strong>KNN (k=25)</strong> gained <strong>+0.0500 ROC-AUC</strong> from <code>StandardScaler</code> (<code>0.6955 &rarr; 0.7455</code>), while tree-based <code>HistGradientBoosting</code> remained invariant (<code>0.7613</code>). In K-Means clustering, unscaled raw counts produced an artificially high Silhouette (<code>0.6232</code>) purely by splitting users on <code>n_ratings</code> (<code>20–2,314</code>), drowning out all 18 genre shares (<code>0–1</code>).
  </div>
</section>

<!-- SECTION 3 -->
<section class="page-break">
  <h2 class="section-title">Section 3: Source Code</h2>
  <p>The project is organized into modular, commented Python files shared identically by <code>notebook/CineMine.ipynb</code>, <code>run_pipeline.py</code>, and the Streamlit GUI (<code>app.py</code>). Key files are listed below in execution order.</p>
  {''.join(code_sections)}
</section>

<!-- SECTION 4 -->
<section class="page-break">
  <h2 class="section-title">Section 4: Visualizations, Comparison Tables & GUI Snapshots</h2>

  <h3>Table 1: Outlier Detection Benchmark (60 Synthetic Bots vs. 6,040 Real Users)</h3>
  {outlier_tbl}

  <h3>Table 1b: Real-User Outlier Summary (No Injected Bots)</h3>
  {real_out_tbl}

  <h3>Table 2: Classification Performance Comparison (Full MovieLens 1M, 800k/200k Split)</h3>
  {clf_tbl}

  <h3>Table 3: Clustering Comparison (k = 5, ARI = {summary['clustering_ari']:.4f})</h3>
  {clust_comp_tbl}

  <h3>Table 3b: Discovered Audience Segments (K-Means, k = 5)</h3>
  {clust_prof_tbl}

  <h3>Table 4: Top 10 Apriori Association Rules Ordered by Lift</h3>
  {rules_tbl}

  <h3>Table 5: Part 5.4 — Effect of Feature Scaling</h3>
  <p><strong>Classification Scaling Impact (100k stratified benchmark):</strong></p>
  {clf_scale_tbl}
  <p><strong>Clustering Scaling Impact (K-Means, k = 5):</strong></p>
  {clust_scale_tbl}

  <h3>Table 6: Hybrid Recommender Temporal Hold-Out Evaluation</h3>
  {rec_tbl}

  <div class="page-break"></div>
  <h3>4.1 Exploratory, Modeling & Comparison Figures</h3>
  {''.join(fig_blocks)}

  <div class="page-break"></div>
  <h3>4.2 Interactive Streamlit GUI Snapshots</h3>
  {''.join(gui_blocks)}
</section>

</body>
</html>
"""


def build_pdf() -> Path:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    html_path = REPORT_DIR / "CineMine_Report.html"
    pdf_path = REPORT_DIR / "CineMine_Report.pdf"

    html_content = _build_html(summary)
    html_path.write_text(html_content, encoding="utf-8")
    print(f"[build_report] Wrote HTML: {html_path} ({html_path.stat().st_size:,} bytes)")

    cmd = [
        CHROME_BIN,
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(f"Chrome PDF generation failed (rc={res.returncode}): {res.stderr}")
    print(f"[build_report] Wrote PDF: {pdf_path} ({pdf_path.stat().st_size:,} bytes)")
    return pdf_path


if __name__ == "__main__":
    build_pdf()
