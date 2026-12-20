"""Generate two team-friendly PDF documents in report/:

1. CineMine_Team_Guide.pdf       — Plain-English explanation of the project, data,
                                   results, Q&A cheat sheet, and 4-member presentation split.
2. CineMine_Code_Walkthrough.pdf — Cell-by-cell walkthrough of notebook/CineMine.ipynb
                                   (all 12 code cells verbatim + src/ internals + app.py guide).
"""

from __future__ import annotations

import html
import json
import subprocess
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
NB_PATH = PROJECT_ROOT / "notebook" / "CineMine.ipynb"
SUMMARY_PATH = PROJECT_ROOT / "outputs" / "results_summary.json"
FIG_DIR = PROJECT_ROOT / "figures"
REPORT_DIR = PROJECT_ROOT / "report"
CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def _render_pdf(html_text: str, stem: str) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    html_path = REPORT_DIR / f"{stem}.html"
    pdf_path = REPORT_DIR / f"{stem}.pdf"
    html_path.write_text(html_text, encoding="utf-8")

    cmd = [
        CHROME_BIN,
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    html_path.unlink(missing_ok=True)
    if res.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(f"PDF generation failed for {stem} (rc={res.returncode}): {res.stderr}")
    print(f"[build_team_docs] Created {pdf_path} ({pdf_path.stat().st_size:,} bytes)")
    return pdf_path


def _tbl(headers: list[str], rows: list[list[Any]]) -> str:
    th = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>"
        for r in rows
    )
    return f"<table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>"


def _fig_html(fname: str, caption: str, max_h: str = "92mm") -> str:
    fpath = FIG_DIR / fname
    if not fpath.exists():
        return ""
    return (
        f'<figure class="fig"><img src="{fpath.as_uri()}" style="max-height:{max_h};" />'
        f"<figcaption>{html.escape(caption)}</figcaption></figure>"
    )


# ===========================================================================
# PDF 1: CineMine_Team_Guide.pdf (Simple Words Guide for the Team)
# ===========================================================================
def build_team_guide_html(s: dict[str, Any]) -> str:
    audit = s["audit"]
    td = s["target_distribution"]
    assoc = s["association"]

    top_clf = s["classification"][0]
    baseline_clf = [r for r in s["classification"] if "Baseline" in r["model"]][0]
    top_out = s["outliers_bot_benchmark"][0]
    iqr_out = [r for r in s["outliers_bot_benchmark"] if "IQR" in r["method"]][0]
    z_out = [r for r in s["outliers_bot_benchmark"] if "Z-Score" in r["method"]][0]
    km_row = [r for r in s["clustering_comparison"] if "K-Means" in r["method"]][0]
    hr_row = [r for r in s["clustering_comparison"] if "Hierarchical" in r["method"]][0]
    rec_base = s["recommender_eval"][0]
    rec_full = s["recommender_eval"][-1]
    top_rule = assoc["top_10_rules"][0]

    seg_rows = [
        [f"Cluster {r['cluster_kmeans']}", r["segment_name"], f"{int(r['user_count']):,} ({r['user_pct']:.1f}%)",
         f"{r['mean_rating']:.2f}★", f"{r['n_ratings']:.0f}"]
        for r in s["cluster_profiles"]
    ]

    rec_rows = [
        [r["strategy"], f"{r['precision_at_10']:.4f}", f"{r['hit_rate_at_10']*100:.1f}%"]
        for r in s["recommender_eval"]
    ]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>CineMine — Simple Team Guide</title>
<style>
  @page {{ size: A4; margin: 15mm 14mm 15mm 14mm; }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    color: #1f2937; font-size: 9.6pt; line-height: 1.5; margin: 0;
  }}
  .hero {{
    background: linear-gradient(135deg, #102a43 0%, #1d4e89 60%, #2a6f97 100%);
    color: #fff; padding: 28px 26px; border-radius: 12px; margin-bottom: 16px;
  }}
  .hero .pill {{
    display: inline-block; padding: 3px 10px; border-radius: 99px;
    border: 1px solid rgba(255,255,255,0.35); font-size: 7.8pt; letter-spacing: 0.08em; text-transform: uppercase;
  }}
  .hero h1 {{ font-size: 25pt; margin: 10px 0 6px 0; line-height: 1.15; }}
  .hero p {{ margin: 0; font-size: 10.8pt; color: #dbeafe; }}
  .team-strip {{
    margin-top: 14px; padding-top: 10px; border-top: 1px solid rgba(255,255,255,0.25);
    font-size: 9.3pt; color: #eff6ff; font-weight: 600;
  }}
  h2 {{
    font-size: 14pt; color: #102a43; border-bottom: 2px solid #1d4e89;
    padding-bottom: 3px; margin: 16px 0 8px 0; break-after: avoid;
  }}
  h3 {{ font-size: 10.8pt; color: #1d4e89; margin: 11px 0 4px 0; break-after: avoid; }}
  p {{ margin: 4px 0 7px 0; }}
  ul {{ margin: 4px 0 8px 18px; padding: 0; }}
  li {{ margin-bottom: 3.5px; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin: 8px 0 12px 0; }}
  .grid-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin: 10px 0 12px 0; }}
  .card {{
    background: #f4f7fb; border: 1px solid #d5e0ee; border-radius: 8px; padding: 10px 12px;
    break-inside: avoid;
  }}
  .card strong {{ color: #102a43; }}
  .kpi {{
    background: #eef5fc; border: 1px solid #c9ddf2; border-radius: 8px;
    padding: 9px 8px; text-align: center;
  }}
  .kpi .v {{ font-size: 14pt; font-weight: 700; color: #102a43; }}
  .kpi .l {{ font-size: 7.4pt; color: #475569; text-transform: uppercase; margin-top: 2px; }}
  .callout {{
    background: #ecfdf5; border-left: 4px solid #059669; padding: 9px 12px;
    border-radius: 4px; margin: 8px 0 11px 0; break-inside: avoid; font-size: 9.2pt;
  }}
  .warn {{
    background: #fff7ed; border-left: 4px solid #d97706; padding: 9px 12px;
    border-radius: 4px; margin: 8px 0 11px 0; break-inside: avoid; font-size: 9.2pt;
  }}
  table {{ width: 100%; border-collapse: collapse; margin: 6px 0 12px 0; font-size: 8.6pt; break-inside: avoid; }}
  th {{ background: #1d4e89; color: #fff; text-align: left; padding: 5px 7px; border: 1px solid #163b68; }}
  td {{ padding: 4.5px 7px; border: 1px solid #d6deea; vertical-align: top; }}
  tbody tr:nth-child(even) {{ background: #f8fafd; }}
  .gui-tip {{
    background: #eff6ff; border-left: 4px solid #2563eb; padding: 7px 11px;
    border-radius: 4px; margin: 6px 0 10px 0; break-inside: avoid; font-size: 8.6pt; line-height: 1.42;
  }}
  .gui-tip strong {{ color: #1e3a8a; }}
  .fig {{
    border: 1px solid #dce4ef; border-radius: 6px; padding: 6px; margin: 8px 0 12px 0;
    text-align: center; background: #fff; break-inside: avoid;
  }}
  .fig img {{ max-width: 100%; object-fit: contain; }}
  figcaption {{ font-size: 8pt; color: #475569; text-align: left; margin-top: 4px; }}
  .qa {{ background: #f8fafc; border: 1px solid #dbe4ef; border-radius: 7px; padding: 8px 11px; margin-bottom: 7px; break-inside: avoid; }}
  .qa .q {{ font-weight: 700; color: #102a43; margin-bottom: 2px; }}
  .page-break {{ page-break-before: always; }}
  code {{ background: #eef2f7; padding: 1px 4px; border-radius: 3px; font-size: 8.4pt; font-family: "SFMono-Regular", Menlo, monospace; }}
</style>
</head>
<body>

<div class="hero">
  <span class="pill">Internal Study Guide — Plain English</span>
  <h1>CineMine Explained Simply</h1>
  <p>Everything our team needs to understand, explain, and defend our Data Mining project in simple everyday words.</p>
  <div class="team-strip">Team: Youssef Zein &nbsp;&bull;&nbsp; Hady Hesham &nbsp;&bull;&nbsp; Mohammed Sherif &nbsp;&bull;&nbsp; Mohammed Saber</div>
</div>

<h2>1. The Project in 60 Seconds</h2>
<p>Think of <strong>CineMine</strong> as a mini Netflix brain built purely out of our course&rsquo;s <strong>four required data mining topics</strong>. Given real movie ratings from <strong>MovieLens 1M</strong>, it solves three practical jobs for a streaming platform:</p>
<div class="grid-4">
  <div class="kpi"><div class="v">1</div><div class="l">Catch fake / bot accounts</div></div>
  <div class="kpi"><div class="v">2</div><div class="l">Predict if you&rsquo;ll like a movie</div></div>
  <div class="kpi"><div class="v">3</div><div class="l">Group similar viewers</div></div>
  <div class="kpi"><div class="v">4</div><div class="l">Explain &ldquo;because you liked X&rdquo;</div></div>
</div>
<p><strong>Why this idea is smart:</strong> The brief only requires <em>one</em> of the four topics (Outliers, Classification, Clustering, or Association Rules). By framing a movie recommender out of <strong>all four</strong> techniques working together, every single chart and metric in the rubric fits naturally with zero awkwardness.</p>

<div class="grid-2">
  <div class="card"><strong>Outlier Detection = Security Guard</strong><br/>Spots suspicious bots or extreme accounts (like rating 300 movies 5 stars in one day) so they don&rsquo;t pollute recommendations.</div>
  <div class="card"><strong>Clustering = Audience Scout</strong><br/>Groups viewers with similar genre tastes (e.g., Action/Sci-Fi lovers vs. Drama/Romance lovers) so new users still get great picks.</div>
  <div class="card"><strong>Association Rules = Pattern Finder</strong><br/>Finds &ldquo;if you loved X, you&rsquo;ll probably love Y&rdquo; rules so every recommendation comes with a clear, human-readable reason.</div>
  <div class="card"><strong>Classification = Final Judge</strong><br/>Scores each candidate movie with a percentage probability <em>P(you will like this)</em> to sort the final Top-10 list.</div>
</div>

<h2>2. Understanding Our Data (MovieLens 1M) Simply</h2>
<p>MovieLens 1M is a real, classic dataset collected by GroupLens (University of Minnesota) between 2000 and 2003. It comes as <strong>three plain text files</strong> separated by <code>::</code>:</p>
{_tbl(
    ["File", "Size", "What one row looks like (in plain words)", "Example"],
    [
        ["ratings.dat", f"{audit['raw_shapes']['ratings'][0]:,} rows", "Who rated which movie, what score (1–5 stars), and when", "User 1 gave Movie 1193 five stars on Dec 31, 2000"],
        ["users.dat", f"{audit['raw_shapes']['users'][0]:,} rows", "Anonymous user info: gender, age group, job code, zip code", "User 1: Female, Under 18, K-12 student, zip 48067"],
        ["movies.dat", f"{audit['raw_shapes']['movies'][0]:,} rows", "Movie ID, title with release year, and pipe-separated genres", "Movie 2571: Matrix, The (1999) — Action|Sci-Fi|Thriller"],
    ],
)}

<h3>What We Cleaned (And What We Honesty-Reported)</h3>
<ul>
  <li><strong>No fake problems made up:</strong> The raw files have <strong>0 missing cells</strong>, <strong>0 duplicate ratings</strong>, and <strong>0 impossible values</strong> (all ratings are 1–5, all timestamps are 2000–2003, all years are 1900–2003). We honestly report &ldquo;0 found&rdquo; where the data was already clean.</li>
  <li><strong>Real fixes we performed:</strong> Fixed <strong>{audit['string_normalization']['trailing_article_titles_fixed']}</strong> awkward movie titles (<code>&quot;Matrix, The (1999)&quot; &rarr; &quot;The Matrix&quot;</code>), cleaned <strong>{audit['string_normalization']['non_5_digit_zip_codes']}</strong> weird zip codes (then dropped <code>zip_code</code> because it&rsquo;s just an ID), converted gender codes (<code>M/F &rarr; male/female</code>), and turned numeric age/job codes into readable labels.</li>
  <li><strong>Real missing values after merging:</strong> When we joined movies with rating stats, <strong>{audit['unrated_movies_count']} movies had zero ratings</strong>, creating real <code>NaN</code> blanks. We filled those skewed blanks with the <strong>median</strong> (<code>{audit['imputation_medians']['n_ratings']}</code> ratings, <code>{audit['imputation_medians']['mean_rating']:.2f}</code> avg stars) instead of the mean so blockbusters didn&rsquo;t pull the fill value up.</li>
  <li><strong>Why we kept extreme users:</strong> Some real users rated over 2,000 movies. Those aren&rsquo;t typos—they&rsquo;re super-fans (or bots!), so we <strong>kept them</strong> for Outlier Detection rather than deleting them during cleaning.</li>
</ul>

<h3>How We Reshaped the Data Into 3 Working Tables</h3>
<ul>
  <li><code>user_profiles</code> (<strong>6,040 rows &times; 32 cols</strong>): One row per user. Used for <strong>Outlier Detection</strong> and <strong>Clustering</strong>. Tracks how many movies they rated, average score, rating spread, activity speed (ratings/day), and % of ratings in each of 18 genres.</li>
  <li><code>ratings_clean</code> (<strong>1,000,209 rows &times; 33 cols</strong>): One row per rating, enriched with user demographics, movie year, 18 genre flags, readable date, and our target column <code>liked = 1</code> if <code>rating &ge; 4</code> (<strong>{td['liked_pct']:.1f}%</strong> liked). Used for <strong>Charts</strong> and <strong>Classification</strong>.</li>
  <li><code>basket_df</code> (<strong>6,032 rows &times; 300 cols</strong>): Think of each user as having a &ldquo;shopping cart&rdquo; filled with the top-300 popular movies they gave 4 or 5 stars (<code>True</code>/<code>False</code> grid). Used for <strong>Apriori Association Rules</strong>.</li>
</ul>
<div class="warn"><strong>License reminder:</strong> MovieLens&rsquo;s license says we cannot redistribute the raw data files inside our zip. That&rsquo;s why we ship <code>download_data.py</code> instead (the assignment brief explicitly allows this). Anyone who runs <code>python download_data.py</code> gets the exact same data in seconds.</div>

<div class="page-break"></div>
<h2>3. What We Built — Every Technique in Simple Words</h2>

<h3>Part 3: The 7 Exploratory Charts (Same Charts Shown in the GUI <code>Data</code> Tab)</h3>
<p>Before running any ML, we plotted all 7 required charts: (1) <strong>weekly activity over time</strong> with a 4-week rolling average and &plusmn;3&sigma; alert lines (big onboarding spike in late 2000), (2) <strong>bar charts</strong> of liked vs. not-liked counts, top-10 movies, and ratings per genre, (3) <strong>histograms + a Q-Q plot</strong> showing user rating counts are skewed while average ratings are roughly bell-shaped, (4) <strong>pie charts</strong> of 1–5 star shares, (5) <strong>before/after box plots</strong> proving valid heavy raters stayed intact, (6) a <strong>bubble plot</strong> of volume vs. average score, and (7) <strong>anomaly score histograms</strong> with the vertical cutoff line.</p>
{_fig_html("gui_01_data.png", "GUI Data Tab: MovieLens 1M loader, KPI cards, cleaned ratings preview, and Cleaning Audit / Exploratory Charts tabs.", "68mm")}
{_fig_html("fig01_time_series_control_limits.png", "Exploratory Charts tab (1/2): Weekly rating volume & average rating with 4-week rolling mean and ±3σ control limits.", "68mm")}
{_fig_html("fig02_bar_charts.png", "Exploratory Charts tab (2/2): Liked vs. Not Liked counts, Top 10 most-rated movies, and ratings per genre.", "62mm")}
<div class="gui-tip"><strong>How to explain this in the GUI (<code>Data</code> &rarr; Exploratory Charts):</strong> Point at the late-2000 spike crossing the orange <code>+3&sigma;</code> line (peak user onboarding), show that <code>57.5%</code> of ratings are liked (&ge;4&starf;), and note Drama &amp; Comedy dominate catalog volume.</div>

<div class="page-break"></div>
<h3>Part 4.1: Outlier Detection (Catching Suspicious Bots — GUI <code>Outliers</code> Tab)</h3>
<p>MovieLens doesn&rsquo;t tell us which accounts are bots. Without ground-truth labels, you can&rsquo;t draw a ROC curve or measure Precision/Recall. So we made a fair benchmark: on a <em>separate copy</em> of the users table, we added <strong>60 clearly labeled fake bots</strong> (20 five-star spam bots, 20 one-star review-bomb bots, 20 rapid-fire scraper bots), tested all 5 detectors, and then removed the fake bots before all later steps.</p>
<ul>
  <li><strong>Winner — {top_out['method']}:</strong> Caught <strong>{top_out['true_positives']}/60</strong> bots with only <strong>{top_out['false_positives']}</strong> false alarms (<strong>ROC-AUC = {top_out['roc_auc']:.4f}</strong>, <strong>F1 = {top_out['f1']:.4f}</strong>, <strong>PR-AUC = {top_out['pr_auc']:.4f}</strong>). It isolates weird combinations of features across all dimensions at once.</li>
  <li><strong>Runner-up — {z_out['method']}:</strong> Simple math (how many standard deviations away from average on average). Caught <strong>56/60</strong> bots (<strong>Recall = {z_out['recall']*100:.1f}%</strong>, <strong>F1 = {z_out['f1']:.4f}</strong>).</li>
  <li><strong>Why {iqr_out['method']} struggled:</strong> It caught all 60 bots, <em>but</em> flagged <strong>32.7% of normal real users</strong> (<code>Precision = {iqr_out['precision']*100:.1f}%</code>)! That happens because normal activity counts are heavily right-skewed—a symmetric Tukey fence mistakes loyal movie buffs for bots.</li>
</ul>
{_fig_html("gui_02_outliers.png", "Live GUI Outliers Tab output: KPI cards, Anomaly Score histogram with red threshold line, Bubble Scatter, Confusion Matrix, ROC & PR curves.", "74mm")}
{_fig_html("fig08_outlier_roc_pr.png", "Comparison of all 5 outlier detectors on the same ROC & Precision-Recall axes (why Isolation Forest beats IQR).", "52mm")}
<div class="gui-tip"><strong>How to explain this in the GUI (<code>Outliers</code> tab):</strong> Left histogram shows everyone right of the red dashed line gets flagged. Bubble plot shows red triangles sitting in the 5&starf; spam top edge, 1&starf; bomb bottom edge, and high-volume right edge. Confusion matrix shows <code>53/60</code> bots caught with <code>6,001</code> normal users left untouched. Try switching the dropdown to <code>IQR (1.5×)</code> live to show the false alarms jump!</div>

<div class="page-break"></div>
<h3>Part 4.2: Classification (&ldquo;Will This User Like This Movie?&rdquo; — GUI <code>Classification</code> Tab)</h3>
<p>We turned every rating into a simple yes/no question: <code>liked = 1</code> if the user gave <strong>4 or 5 stars</strong>, else <code>0</code>. Always guessing &ldquo;yes&rdquo; (our dumb Majority Baseline) only scores <strong>{baseline_clf['accuracy']*100:.2f}%</strong> accuracy (and <code>0.500</code> AUC).</p>
<div class="callout"><strong>How we upgraded our accuracy (from 70.4% &rarr; {top_clf['accuracy']*100:.2f}%!):</strong> Our first draft only used 10% of the data (100k rows) and 4 basic stats, getting <code>70.4%</code> accuracy (<code>0.761</code> AUC). When we switched to <strong>all 1,000,209 ratings</strong> (800k train / 200k test) and added smarter, leak-free clues—(a) user &amp; movie rating bias + spread, (b) how much this user likes <em>this specific genre</em> compared to their average, and (c) a 20-factor <code>TruncatedSVD</code> taste match score computed <strong>out-of-fold</strong> so no row ever cheats using its own answer—<strong>{top_clf['model']}</strong> jumped to <strong>{top_clf['accuracy']*100:.2f}% accuracy, {top_clf['f1']:.4f} F1, {top_clf['roc_auc']:.4f} ROC-AUC, and {top_clf['pr_auc']:.4f} PR-AUC</strong>!</div>
<p><em>Good to know if the professor asks:</em> Why not 95%? Because real humans are noisy—the same person sometimes gives a movie 3★ on Monday and 4★ on Friday. Without cheating (data leakage), ~74% accuracy / ~0.81 AUC on MovieLens 1M binary liking is genuinely strong.</p>
{_fig_html("fig10_classifier_roc_pr.png", "ROC and Precision-Recall curves matching the GUI Classification tab (full 1M dataset: all 5 models clearly beat the dashed baseline).", "68mm")}
{_fig_html("fig12_classifier_confusion_matrices.png", "Confusion matrices on the 200,042 held-out test ratings (same layout you see when clicking Run in the GUI).", "52mm")}
<div class="gui-tip"><strong>How to explain this in the GUI (<code>Classification</code> tab):</strong> On the Confusion Matrix, the diagonal (top-left &amp; bottom-right) are <em>correct</em> guesses; off-diagonal are mistakes. On the ROC curve, higher and further left = better (<code>AUC = 0.812</code> vs. <code>0.500</code> coin flip). Keep the default <code>100,000</code> sample for a fast demo, then open the bottom expander to show the full 1M table!</div>

<div class="page-break"></div>
<h3>Part 4.3: Clustering (Finding 5 Types of Movie Fans — GUI <code>Clustering</code> Tab)</h3>
<p>We grouped all 6,040 users based on what genres they watch, their average rating, and how active they are (log-scaled). Comparing <strong>K-Means</strong> vs. <strong>Hierarchical (Ward)</strong> at <code>k = 5</code>, K-Means won with tighter groups (<strong>SSE = {km_row['sse']:,.0f}</strong> vs. {hr_row['sse']:,.0f}) and cleaner separation (<strong>Silhouette = {km_row['silhouette']:.4f}</strong> vs. {hr_row['silhouette']:.4f}). Here are the 5 viewer personas it discovered:</p>
{_tbl(["Cluster", "Persona Name", "Users (Share)", "Avg Rating", "Avg # Ratings"], seg_rows)}
{_fig_html("fig13_clustering_elbow_dendrogram.png", "Elbow curve (SSE vs. k), Silhouette score, and Ward dendrogram — same Elbow view shown in the GUI Clustering tab.", "60mm")}
{_fig_html("fig14_clustering_pca_heatmap.png", "The 5 viewer segments in 2D PCA space and the genre-affinity heatmap (red = watches more than average, blue = less).", "68mm")}
<div class="gui-tip"><strong>How to explain this in the GUI (<code>Clustering</code> tab):</strong> Use the <strong>Elbow Curve</strong> to show why <code>k=5</code> sits near the bend where SSE stops dropping sharply. Point at the <strong>2D PCA</strong> plot to show the 5 colored user blobs, and use the <strong>Heatmap</strong> (red cells!) to name each group (e.g., Action/Sci-Fi red for Cluster 2, Children&rsquo;s/Animation red for Cluster 1).</div>

<div class="page-break"></div>
<h3>Part 4.4: Association Rules (Apriori — &ldquo;Fans of X Also Loved Y&rdquo; — GUI <code>Association Rules</code> Tab)</h3>
<p>Just like supermarket basket analysis (&ldquo;bread &rarr; butter&rdquo;), Apriori scans our 6,032 user baskets of liked movies and finds combos that appear together way more than chance. It found <strong>{assoc['n_frequent_itemsets']:,} frequent movie groups</strong> and <strong>{assoc['n_rules']:,} strong rules</strong> in just <strong>{assoc['runtime_seconds']}s</strong>.</p>
<ul>
  <li><strong>Support:</strong> How common is the combo overall? (<code>0.10</code> = at least 10% of users liked all movies in the rule.)</li>
  <li><strong>Confidence:</strong> If someone liked the left side, how often did they also like the right side? (<code>0.76</code> = 76% of the time!)</li>
  <li><strong>Lift:</strong> How much <em>more likely</em> is the combo compared to pure coincidence? (<code>&gt; 1.0</code> = real connection; <code>3.59</code> = 3.59&times; more likely!)</li>
</ul>
<p><strong>Coolest rule found:</strong> <em>{html.escape(top_rule['rule_str'])}</em> — <strong>Support = {top_rule['support']:.3f}</strong>, <strong>Confidence = {top_rule['confidence']*100:.1f}%</strong>, <strong>Lift = {top_rule['lift']:.2f}&times;</strong>.</p>
{_fig_html("fig15_association_rules_lift.png", "Exact plot rendered in the GUI Association Rules tab: Top 15 rules ranked by Lift + Support vs. Confidence scatter.", "68mm")}
<div class="gui-tip"><strong>How to explain this in the GUI (<code>Association Rules</code> tab):</strong> Left bar chart shows the strongest movie connections (crime classics &amp; action trilogies at 3.2&ndash;3.6&times; lift). Right scatter shows every dot is a rule: brighter yellow dots in the top-left are niche-but-super-strong rules, dots further right are blockbuster combos.</div>

<h3>Part 4.5: The Hybrid Recommender &amp; Proof It Works (GUI <code>Recommend for Me</code> Tab)</h3>
<p>When you ask CineMine for 10 movie recommendations, it runs <strong>3 steps</strong>: (1) find unseen movies triggered by <strong>Apriori rules</strong> matching what you liked; (2) if you&rsquo;re new or need more picks, fill up using the top Bayesian-weighted movies from your <strong>K-Means cluster</strong>; (3) re-rank everything using our <strong>HistGradientBoosting classifier&rsquo;s <code>P(like)</code></strong> score. Every movie shows a clear reason like <em>&ldquo;Because you liked Star Wars IV &amp; The Matrix (lift=2.08, conf=0.86)&rdquo;</em>.</p>
<p>To prove it works without cheating, we hid each user&rsquo;s <strong>last 10 ratings chronologically</strong> (like predicting the future!) across 294 active users and checked how often our Top-10 picks matched movies they actually went on to love:</p>
<div class="grid-2">
  <div>{_tbl(["Strategy", "Precision@10", "Hit-Rate@10"], rec_rows)}
  <p>Every layer added real lift! The Full Hybrid recommender gets <strong>2.15&times; higher Precision@10</strong> ({rec_full['precision_at_10']:.4f} vs. {rec_base['precision_at_10']:.4f}) and <strong>+86% higher Hit-Rate@10</strong> than simply recommending popular movies.</p></div>
  <div>{_fig_html("fig17_recommender_evaluation.png", "Each data mining layer improves real hold-out hit rate.", "54mm")}</div>
</div>
{_fig_html("gui_03_recommender.png", "Live GUI Recommend for Me tab: User 1's segment card, ratings summary, and Top-10 ranked picks with scores & reasons.", "66mm")}
<div class="gui-tip"><strong>Live demo trick (<code>Recommend for Me</code> tab):</strong> Switch to <strong>Cold-Start (Pick Favorite Movies)</strong> and ask the professor for 3 movies they like—click <em>Get Recommendations</em> to show live ranked picks plus the reason behind each recommendation and the Hybrid Score vs. <code>P(like)</code> bar chart underneath!</div>

<div class="page-break"></div>
<h3>Part 5.4: Why Feature Scaling Mattered (One Simple Analogy)</h3>
<p>Imagine comparing people by <em>height in centimeters</em> (150–200) vs. <em>number of cars</em> (0–3). Without scaling, height dominates all distance calculations! We saw the exact same thing:</p>
<ul>
  <li><strong>KNN (k=25):</strong> Jumped from <code>0.6955</code> to <strong><code>0.7455</code> ROC-AUC (+0.050)</strong> once we applied <code>StandardScaler</code>.</li>
  <li><strong>HistGradientBoosting:</strong> Barely changed (<code>0.7613</code> either way) because decision trees only care about order, not scale.</li>
  <li><strong>K-Means:</strong> Unscaled data had a misleadingly high Silhouette (<code>0.623</code>) <em>only</em> because <code>n_ratings</code> (20–2,314) crushed all 18 genre shares (0–1). Scaling made K-Means group people by actual movie taste!</li>
</ul>
{_fig_html("fig16_scaling_comparison.png", "Side-by-side scaling impact: toggle StandardScaler in the GUI Classification & Clustering tabs to reproduce this live.", "64mm")}
<div class="gui-tip"><strong>How to show this live in the GUI:</strong> Open <code>Classification</code>, pick <code>KNN (k=25)</code>, and run once with <em>Apply StandardScaler</em> unchecked and once checked — you&rsquo;ll see ROC-AUC jump ~+0.05 live! Do the same in <code>Clustering</code> switching between <code>Unscaled (raw counts)</code> and <code>StandardScaler</code>.</div>

<h3>Part 6: Launching the Interactive Streamlit App</h3>
<p>Run <code>.venv/bin/streamlit run app.py</code> in the project folder. Anyone—even a non-technical user—can switch across all 6 pages: <strong>Data</strong> (default MovieLens 1M or upload a custom CSV), <strong>Outliers</strong>, <strong>Clustering</strong>, <strong>Association Rules</strong>, <strong>Classification</strong>, and <strong>Recommend for Me</strong>.</p>

<div class="page-break"></div>
<h2>4. Professor Defense Q&amp;A Cheat Sheet</h2>
<p>Quick 2-sentence answers for the toughest questions a professor might ask during the demo:</p>

<div class="qa"><div class="q">Q1: &ldquo;Why didn&rsquo;t you just use collaborative filtering / neural networks?&rdquo;</div>
<div>The brief requires one of the four core topics (outliers, classification, clustering, association rules). Building our recommender out of all four makes every prediction interpretable and satisfies every rubric requirement directly—plus we still included a leak-free 20-factor SVD feature inside classification for strong accuracy.</div></div>

<div class="qa"><div class="q">Q2: &ldquo;How do you know there&rsquo;s no data leakage in your 73.95% classifier accuracy?&rdquo;</div>
<div>We split the data 80/20 <em>before</em> computing any historical user/movie stats. Inside the training set, our custom <code>HistoricalStatsEncoder</code> computes all user/movie biases, genre affinities, and SVD vectors <strong>out-of-fold (5-fold)</strong> so no training row ever sees its own target label.</div></div>

<div class="qa"><div class="q">Q3: &ldquo;Why did you inject 60 fake bots into Outlier Detection? Isn&rsquo;t that cheating?&rdquo;</div>
<div>No—it&rsquo;s standard evaluation practice when real anomaly labels don&rsquo;t exist. We kept the fake bots strictly inside a separate copy solely to compute ROC/PR curves and compare all 5 detectors fairly, and removed them completely before clustering, Apriori, classification, and recommendations.</div></div>

<div class="qa"><div class="q">Q4: &ldquo;MovieLens has 0 raw missing values and 0 duplicates. Did you actually do Part 2 cleaning?&rdquo;</div>
<div>Yes! We audited everything honestly instead of inventing fake errors, fixed 807 malformed movie titles and 81 non-5-digit zip codes, dropped <code>zip_code</code>, and median-imputed 177 genuinely unrated movies created when merging movies with rating stats.</div></div>

<div class="qa"><div class="q">Q5: &ldquo;Why is IQR precision only 3% on outlier detection?&rdquo;</div>
<div>Because user rating counts are heavily right-skewed (power users rate 1,000+ movies). Symmetric Tukey fences flag 32.7% of legitimate active viewers as anomalies, proving why multivariate methods like Isolation Forest (<code>F1 = 0.6974</code>) work much better here.</div></div>

<div class="qa"><div class="q">Q6: &ldquo;Why is K-Means Silhouette 0.108 scaled but 0.623 unscaled?&rdquo;</div>
<div>Unscaled Silhouette is a trap: raw <code>n_ratings</code> (20–2,314) completely overwhelms the 18 genre shares (0–1), so K-Means only splits users into &ldquo;low/medium/high volume&rdquo; buckets. Scaling puts every genre on equal footing so clusters represent real movie taste, which is why K-Means beats popularity in the recommender.</div></div>

<div class="qa"><div class="q">Q7: &ldquo;Why is Precision@10 = 0.0350? Isn&rsquo;t 3.5% low?&rdquo;</div>
<div>In top-10 retrieval over ~3,700 unseen movies where each user only has up to 10 held-out future ratings, even random guessing gets ~0.002 and Popularity Baseline gets 0.0163. Scoring 0.0350 (2.15&times; baseline) and hitting at least one future loved movie for <strong>23.5%</strong> of users is a strong practical win.</div></div>

<div class="qa"><div class="q">Q8: &ldquo;Why isn&rsquo;t the dataset folder inside the submitted zip?&rdquo;</div>
<div>GroupLens&rsquo;s license forbids redistributing the raw MovieLens files. The project brief allows providing download instructions instead, so our zip includes <code>download_data.py</code> and exact instructions in <code>README.md</code>.</div></div>

<h2>5. Suggested 4-Person Presentation Split (~10 min total)</h2>
{_tbl(
    ["Team Member", "Owns Section", "What to Show / Talk About (~2.5 min each)"],
    [
        ["Youssef Zein", "Intro, Data & Cleaning + Live Demo Open", "60-second pitch, MovieLens 1M structure, honest cleaning audit (807 titles, 177 imputed movies), show Streamlit Data tab & time-series chart."],
        ["Hady Hesham", "Outlier Detection (Bot Catcher)", "Why we benchmark with 60 fake bots, compare Isolation Forest vs RMS Z-Score vs IQR skew trap, show Streamlit Outliers tab + ROC/PR curves."],
        ["Mohammed Sherif", "Classification & Scaling Impact", "Binary liked target, how we raised accuracy 70.4% → 73.95% with full 1M data + OOF stats + 20-SVD + HistGB, why scaling boosted KNN +0.05 AUC."],
        ["Mohammed Saber", "Clustering, Apriori & Hybrid Recommender", "5 viewer segments + heatmap, top Apriori rules (Reservoir Dogs → Pulp Fiction), Hybrid Recommender hold-out win (2.15× baseline), live Cold-Start demo!"],
    ],
)}

</body>
</html>
"""


# ===========================================================================
# PDF 2: CineMine_Code_Walkthrough.pdf (Cell-by-Cell Code Walkthrough)
# ===========================================================================
CELL_NOTES: dict[int, dict[str, str]] = {
    1: {
        "title": "Setup, Imports & Project Paths",
        "plain": (
            "Adds the parent project directory (<code>..</code>) to Python&rsquo;s import path so the notebook can reuse our clean "
            "modules inside <code>src/</code> instead of dumping 1,500 lines of code directly into the notebook. "
            "Turns on <code>%matplotlib inline</code> so charts render right below each cell, imports NumPy/Pandas/Seaborn/Matplotlib, "
            "and defines <code>DATA_DIR</code> (<code>data/ml-1m</code>) and <code>FIG_DIR</code> (<code>figures</code>)."
        ),
        "hood": "All heavy logic lives in <code>src/*.py</code>, which is shared identically by <code>CineMine.ipynb</code>, <code>run_pipeline.py</code>, and <code>app.py</code>—so editing a bug once fixes all three.",
        "out": "Prints <code>Project root: .../Data Mining/Project</code>.",
    },
    3: {
        "title": "Part 2.1–2.2: Load Raw Data & Run Full Cleaning Pipeline",
        "plain": (
            "Loads the three raw <code>::</code>-delimited MovieLens files (<code>ratings.dat</code>, <code>users.dat</code>, <code>movies.dat</code>), "
            "prints their shapes and raw missing-value counts, and then runs <code>clean_and_preprocess(...)</code>. "
            "Displays the string normalization results, duplicate counts, dropped columns, genuine missingness after left-joining movies with ratings, "
            "and the medians used for imputation."
        ),
        "hood": (
            "Inside <code>src/preprocessing.py</code>: reads with <code>encoding='ISO-8859-1'</code> (UTF-8 crashes on accented titles); "
            "uses regex <code>_TITLE_YEAR_RE</code> and <code>_TRAILING_ARTICLE_RE</code> to extract release year and move trailing <em>The/A/An</em> to the front; "
            "normalizes zip codes and drops <code>zip_code</code>, <code>zip_prefix</code>, <code>gender_raw</code>; checks <code>duplicated()</code> on IDs and <code>(user_id, movie_id)</code> pairs; "
            "filters only impossible bounds (rating 1–5, year 1900–2003, timestamps 2000–2004); multi-hot encodes 18 genres; "
            "left-joins movie rating stats (exposing 177 unrated movies!) and applies <code>SimpleImputer(strategy='median')</code> for numeric stats and <code>most_frequent</code> for categoricals; "
            "and builds tidy <code>user_profiles</code> and <code>ratings_clean</code> tables."
        ),
        "out": "0 raw nulls, 0 duplicates, 0 impossible values; 807 titles fixed, 81 non-5-digit zips normalized, 177 unrated movies median-imputed (n_ratings median = 123.5, mean_rating = 3.332).",
    },
    5: {
        "title": "Part 2.3: Inspect Tidy Tables, Scaled Versions & Basket Matrix",
        "plain": (
            "Pulls <code>ratings_clean</code>, <code>user_profiles</code>, <code>movies_clean</code>, and <code>movie_profiles</code> out of the <code>prep</code> dict. "
            "Previews <code>user_profiles</code> and compares the first 3 users across unscaled <code>X_user_raw</code>, standardized <code>X_user_std</code>, "
            "and min-max normalized <code>X_user_minmax</code>. Finally calls <code>build_basket_matrix(...)</code> to create the one-hot boolean movie table needed by Apriori."
        ),
        "hood": (
            "<code>build_basket_matrix</code> filters to liked ratings (<code>rating &ge; 4</code>) among the <code>top_n=300</code> most-rated movies "
            "(keeping Apriori fast and avoiding ultra-rare noise) and pivots into a boolean DataFrame where each row is a user, each column is a movie title, and <code>True</code> means the user liked it."
        ),
        "out": "<code>user_profiles</code> shape (6,040, 32); <code>basket_df</code> shape (6,032, 300) boolean.",
    },
    8: {
        "title": "Part 3.1: Time-Series Control Limits & Bar Charts",
        "plain": (
            "Calls <code>plots.plot_time_series_control_limits</code> and <code>plots.plot_bar_charts</code>, displays both charts inline with <code>plt.show()</code>, "
            "and saves PNG snapshots to <code>figures/fig01_...</code> and <code>figures/fig02_...</code>."
        ),
        "hood": (
            "In <code>src/plots.py</code>: resamples ratings weekly (<code>resample('W')</code>), trims partial first/last boundary weeks so control limits aren&rsquo;t distorted, "
            "computes a 4-week rolling mean plus horizontal <code>mean &plusmn; 3*std</code> upper/lower control limits. "
            "<code>plot_bar_charts</code> creates 3 side-by-side panels: target class counts, Top-10 most-rated movies, and total ratings per genre."
        ),
        "out": "Generates <code>fig01_time_series_control_limits.png</code> and <code>fig02_bar_charts.png</code>.",
    },
    10: {
        "title": "Part 3.2: Histograms, Q-Q Plot, Pie Charts & Before/After Box Plots",
        "plain": (
            "Generates and shows three more EDA chart suites: distributions + Q-Q normality check, star-rating &amp; binary-target pie charts, "
            "and box plots comparing key numeric features before vs. after cleaning."
        ),
        "hood": (
            "<code>plot_histograms_and_qq</code> uses <code>scipy.stats.probplot(..., dist='norm')</code> to compare user mean rating quantiles against a theoretical Gaussian line. "
            "<code>plot_boxplots_before_after</code> plots both raw <code>n_ratings</code> and <code>log1p(n_ratings)</code> so skewed heavy-rater tails are clearly visible."
        ),
        "out": "Generates <code>fig03</code>, <code>fig04</code>, and <code>fig05</code> in <code>figures/</code>.",
    },
    13: {
        "title": "Part 4.1: Outlier Detection & Synthetic Bot Benchmark",
        "plain": (
            "Creates a bot-augmented copy of <code>user_profiles</code> using <code>inject_synthetic_bots</code> (20 of each of 3 bot types = 60 bots total). "
            "Evaluates all 5 anomaly detectors against <code>is_bot</code>, then runs them separately on real users only (no bots), prints the top-10 most extreme real users, "
            "and draws the bubble scatter plot and anomaly score histograms with threshold lines."
        ),
        "hood": (
            "Inside <code>src/outliers.py</code>:<br/>"
            "&bull; <strong>Std-Dev (3&sigma;):</strong> <code>max(|x - mean| / std) &gt; 3.0</code> on volume, mean, and rate.<br/>"
            "&bull; <strong>IQR (1.5&times;):</strong> max exceedance outside Tukey fences <code>[Q1 - 1.5*IQR, Q3 + 1.5*IQR]</code>.<br/>"
            "&bull; <strong>Z-Score (RMS):</strong> root-mean-square standardized distance <code>sqrt(mean(z^2)) &gt; 2.5</code> across all 6 profile features.<br/>"
            "&bull; <strong>Mahalanobis:</strong> accounts for feature correlations via regularized covariance inverse <code>sqrt((x-&mu;)&Sigma;<sup>-1</sup>(x-&mu;))</code> with theoretical threshold <code>sqrt(chi2.ppf(0.99, df=6)) = 4.10</code>.<br/>"
            "&bull; <strong>Isolation Forest:</strong> 200 random isolation trees (<code>contamination=0.015</code>); score = <code>-decision_function(X_scaled)</code>."
        ),
        "out": "Isolation Forest leads (F1=0.6974, ROC-AUC=0.9975, PR-AUC=0.8132); RMS Z-Score second (F1=0.6788, Recall=93.3%). Generates <code>fig06</code> &amp; <code>fig07</code>.",
    },
    16: {
        "title": "Part 4.2: Classification Suite on Full 1M Dataset",
        "plain": (
            "Splits all <strong>1,000,209</strong> ratings (<code>sample_size=None</code>) immediately into a stratified 80% train (800,167 rows) and 20% test (200,042 rows) split. "
            "Calls <code>run_classification_suite</code> with 3-fold stratified CV on <code>HistGradientBoosting</code>, <code>Logistic Regression</code>, <code>Random Forest</code>, "
            "<code>Decision Tree</code>, <code>Gaussian Naive Bayes</code>, and a Majority <code>DummyClassifier</code> baseline, then displays the sorted metrics table."
        ),
        "hood": (
            "Inside <code>src/classification.py</code>, <strong><code>HistoricalStatsEncoder</code></strong> is the secret sauce that raised accuracy from 70.4% &rarr; 73.95% with <em>zero</em> leakage:<br/>"
            "&bull; During <code>fit_transform</code> on training data, it runs an internal <strong>5-fold out-of-fold loop</strong> so every row&rsquo;s features are computed only from the other 4 folds.<br/>"
            "&bull; Computes Bayesian-smoothed user &amp; movie biases (<code>cnt*(mean-&mu;)/(cnt+10)</code>), std-devs, and <code>log1p(count)</code>.<br/>"
            "&bull; Computes <code>genre_affinity</code>: how much higher or lower this user rates movies in these genres compared to their own average.<br/>"
            "&bull; Builds a sparse user&times;movie residual matrix and runs <strong>20-factor <code>TruncatedSVD</code></strong> to compute <code>svd_dot = u_factor &middot; v_factor</code>.<br/>"
            "&bull; Feeds demographics (<code>OneHotEncoder</code>), numeric features (<code>StandardScaler</code>), and 18 binary genre flags via <code>ColumnTransformer</code> into each model. Computing the OOF matrix once makes comparing 6 models fast."
        ),
        "out": "HistGradientBoosting wins: Accuracy=0.7395, F1=0.7851, ROC-AUC=0.8123, PR-AUC=0.8450 (CV AUC=0.8067 &plusmn; 0.0001).",
    },
    19: {
        "title": "Part 4.3: K-Means & Hierarchical Clustering + PCA",
        "plain": (
            "Clusters all 6,040 users on taste using <code>run_clustering_comparison(user_profiles, k_opt=5)</code>. "
            "Prints the SSE &amp; Silhouette comparison table, Adjusted Rand Index (how much K-Means and Hierarchical agree), "
            "the 5 human-named segment profiles, their cross-tabulation, and draws the Elbow/Dendrogram and PCA/Heatmap charts."
        ),
        "hood": (
            "Inside <code>src/clustering.py</code>: uses 18 <code>genre_share_*</code> columns + <code>mean_rating</code> + <code>log1p(n_ratings)</code> standardized with <code>StandardScaler</code>. "
            "Sweeps K-Means across <code>k=2..10</code>, fits final K-Means (<code>n_init=20</code>) and Ward <code>AgglomerativeClustering</code>, computes exact within-cluster SSE via <code>compute_sse</code> "
            "(sum of squared distances to cluster centroids), builds the Ward linkage tree for the dendrogram, projects to 2D via <code>PCA(n_components=2)</code>, "
            "and auto-names each cluster using its top 2 genres above dataset average."
        ),
        "out": "K-Means SSE=86,634.71 (Sil=0.1076) vs Hierarchical SSE=93,691.12 (Sil=0.0736), ARI=0.3149. Generates <code>fig13</code> &amp; <code>fig14</code>.",
    },
    22: {
        "title": "Part 4.4: Association Rule Mining with Apriori",
        "plain": (
            "Runs <code>mine_association_rules(basket_df, min_support=0.10, min_confidence=0.50, max_len=3)</code> on the 6,032 &times; 300 boolean liked-movie basket table, "
            "prints runtime and counts, and shows the Top-10 rules sorted by <strong>lift</strong> and by <strong>confidence</strong>."
        ),
        "hood": (
            "Inside <code>src/association.py</code>: calls <code>mlxtend.frequent_patterns.apriori</code> (capped at itemsets of size &le; 3) and <code>association_rules(metric='confidence')</code>. "
            "Includes an adaptive guard that bumps <code>min_support</code> upward if &gt;15,000 itemsets explode or drops it to <code>0.08</code> if &lt;20 rules appear. Adds clean string columns (<code>antecedent_str</code>, <code>consequent_str</code>, <code>rule_str</code>)."
        ),
        "out": "3,196 frequent itemsets and 5,793 rules in 1.7s. Top lift rule: Reservoir Dogs &rarr; Pulp Fiction, The Usual Suspects (lift=3.5905).",
    },
    25: {
        "title": "Part 4.5: Hybrid Recommender & Chronological Hold-Out",
        "plain": (
            "Selects the best non-baseline classifier automatically (<code>HistGradientBoosting</code>), creates a <code>HybridRecommender</code> combining rules + clusters + classifier, "
            "prints sample Top-5 picks for User 1 and for a brand-new cold-start user (favorites: <em>Star Wars IV, The Matrix, Raiders</em>), "
            "then evaluates 4 strategies on a strict chronological hold-out across 294 eligible users and plots the comparison bar chart."
        ),
        "hood": (
            "Inside <code>src/recommender.py</code>:<br/>"
            "&bull; <strong>Speed optimization:</strong> Pre-indexes Apriori rules into an inverted dict (<code>movie_title &rarr; rule_indices</code>) so recommendations run in milliseconds instead of scanning 5,793 rows per user.<br/>"
            "&bull; <strong>3-Stage Scoring:</strong> (1) Match user&rsquo;s liked titles against rule antecedents (score = <code>lift * confidence</code>); "
            "(2) if fewer than <code>3*n</code> candidates, fill with Bayesian-weighted top movies from user&rsquo;s K-Means cluster; "
            "(3) score all candidates with classifier <code>P(like)</code> and blend <code>0.50*p_like + 0.35*norm_score + 0.15*is_rule</code>.<br/>"
            "&bull; <strong>Hold-Out Eval:</strong> Holds out each evaluated user&rsquo;s <em>last 10 ratings chronologically</em> so the recommender never peeks at future movies."
        ),
        "out": "Precision@10 / Hit-Rate@10: Popularity 0.0163 / 12.6% &rarr; Cluster 0.0231 / 17.4% &rarr; Apriori+Cluster 0.0306 / 21.1% &rarr; Full Hybrid 0.0350 / 23.5%. Generates <code>fig17</code>.",
    },
    28: {
        "title": "Part 5.1: Unified Comparison Plots",
        "plain": (
            "Renders and saves six side-by-side comparison figures: Outlier ROC/PR curves (<code>fig08</code>), Outlier metric bar chart (<code>fig09</code>), "
            "Classifier ROC/PR curves (<code>fig10</code>), Classifier metric bar chart (<code>fig11</code>), Classifier confusion matrices (<code>fig12</code>), "
            "and Top-15 Apriori rules by Lift + Support/Confidence scatter (<code>fig15</code>)."
        ),
        "hood": "All plots pull curves and confusion matrices directly from the dicts returned by Cells [13], [16], and [22], ensuring zero duplicated computation and 100% consistency between tables and charts.",
        "out": "Displays and saves <code>fig08</code>–<code>fig12</code> and <code>fig15</code>.",
    },
    29: {
        "title": "Part 5.2 (Part 5.4): Feature Scaling Impact Experiment",
        "plain": (
            "Compares <strong>Unscaled</strong> vs. <strong>StandardScaler</strong> on Logistic Regression, KNN (k=25), and HistGradientBoosting (100k stratified subset so KNN runs quickly), "
            "prints the K-Means scaling comparison (Unscaled vs. StandardScaler vs. MinMaxScaler), and draws the side-by-side chart (<code>fig16</code>)."
        ),
        "hood": (
            "<code>compare_scaling_classifiers</code> uses the exact same out-of-fold feature matrix and toggles only the numeric transformer between <code>'passthrough'</code> and <code>StandardScaler()</code>. "
            "That isolates the pure effect of feature scaling cleanly."
        ),
        "out": "KNN jumps +0.0500 AUC when scaled (0.6955 &rarr; 0.7455); HistGB stays at 0.7613; K-Means unscaled Silhouette (0.623) reveals domination by raw <code>n_ratings</code>. Generates <code>fig16</code>.",
    },
}


def build_code_walkthrough_html(cells: list[dict[str, Any]]) -> str:
    # Build cell map table
    map_rows = []
    for idx, cell in enumerate(cells):
        ctype = cell.get("cell_type", "?")
        src = "".join(cell.get("source", []))
        first_line = next((ln.strip() for ln in src.splitlines() if ln.strip()), "")
        if len(first_line) > 78:
            first_line = first_line[:75] + "..."
        map_rows.append([f"[{idx}]", ctype, first_line])

    blocks = []
    for idx, cell in enumerate(cells):
        if cell.get("cell_type") != "code":
            continue
        code_src = "".join(cell.get("source", []))
        meta = CELL_NOTES.get(
            idx,
            {"title": f"Code Cell [{idx}]", "plain": "Executes notebook step.", "hood": "Uses project modules.", "out": "Produces cell output."},
        )
        blocks.append(
            f"""
            <div class="cell-card">
              <div class="cell-head">
                <span class="badge">Code Cell [{idx}]</span>
                <span class="ctitle">{html.escape(meta['title'])}</span>
              </div>
              <pre><code>{html.escape(code_src)}</code></pre>
              <div class="note-grid">
                <div class="nbox plain"><strong>What this cell does (plain English):</strong><br/>{meta['plain']}</div>
                <div class="nbox hood"><strong>Under the hood (<code>src/</code> internals):</strong><br/>{meta['hood']}</div>
              </div>
              <div class="outbox"><strong>Verified Output / Artifact:</strong> {meta['out']}</div>
            </div>
            """
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>CineMine — Cell-by-Cell Code Walkthrough</title>
<style>
  @page {{ size: A4; margin: 14mm 13mm 14mm 13mm; }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    color: #1f2937; font-size: 9.0pt; line-height: 1.42; margin: 0;
  }}
  .hero {{
    background: linear-gradient(135deg, #111827 0%, #1e3a5f 65%, #2563eb 100%);
    color: #fff; padding: 26px 24px; border-radius: 12px; margin-bottom: 14px;
  }}
  .hero .pill {{
    display: inline-block; padding: 3px 10px; border-radius: 99px;
    border: 1px solid rgba(255,255,255,0.35); font-size: 7.6pt; letter-spacing: 0.08em; text-transform: uppercase;
  }}
  .hero h1 {{ font-size: 24pt; margin: 10px 0 6px 0; }}
  .hero p {{ margin: 0; font-size: 10.2pt; color: #dbeafe; }}
  .team-strip {{
    margin-top: 12px; padding-top: 9px; border-top: 1px solid rgba(255,255,255,0.25);
    font-size: 8.8pt; color: #eff6ff; font-weight: 600;
  }}
  .hero code {{ background: rgba(255,255,255,0.18); color: #ffffff; }}
  h2 {{
    font-size: 13.5pt; color: #111827; border-bottom: 2px solid #2563eb;
    padding-bottom: 3px; margin: 14px 0 8px 0;
  }}
  h3 {{ font-size: 10.4pt; color: #1e3a5f; margin: 10px 0 4px 0; }}
  table {{ width: 100%; border-collapse: collapse; margin: 5px 0 10px 0; font-size: 7.2pt; }}
  th {{ background: #1e3a5f; color: #fff; text-align: left; padding: 3px 5px; border: 1px solid #152b47; }}
  td {{ padding: 2px 5px; border: 1px solid #d7e0ec; vertical-align: top; }}
  tbody tr:nth-child(even) {{ background: #f8fafd; }}
  .cell-card {{
    border: 1px solid #cbd5e1; border-radius: 8px; padding: 10px 12px;
    margin-bottom: 13px; background: #ffffff; break-inside: avoid;
  }}
  .cell-head {{ display: flex; align-items: center; gap: 8px; margin-bottom: 7px; }}
  .badge {{
    background: #1e3a5f; color: #fff; font-weight: 700; font-size: 7.8pt;
    padding: 3px 8px; border-radius: 5px; white-space: nowrap;
  }}
  .ctitle {{ font-weight: 700; font-size: 10.2pt; color: #0f172a; }}
  pre {{
    background: #0f172a; color: #e2e8f0; border-radius: 6px;
    padding: 8px 10px; font-family: "SFMono-Regular", Menlo, Monaco, Consolas, monospace;
    font-size: 6.7pt; line-height: 1.32; white-space: pre-wrap; word-break: break-word;
    margin: 0 0 8px 0;
  }}
  .note-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 6px; }}
  .nbox {{ padding: 7px 9px; border-radius: 5px; font-size: 8.1pt; line-height: 1.38; }}
  .nbox.plain {{ background: #eff6ff; border-left: 3px solid #2563eb; }}
  .nbox.hood {{ background: #f8fafc; border-left: 3px solid #475569; }}
  .outbox {{
    background: #ecfdf5; border: 1px solid #a7f3d0; border-radius: 5px;
    padding: 5px 8px; font-size: 8.0pt; color: #065f46;
  }}
  code {{ background: #eef2f7; padding: 0.5px 3px; border-radius: 3px; font-size: 7.8pt; font-family: "SFMono-Regular", Menlo, monospace; }}
  pre code {{ background: transparent; padding: 0; font-size: inherit; color: inherit; }}
  .app-box {{
    background: #f8fafc; border: 1px solid #cbd5e1; border-left: 4px solid #2563eb;
    border-radius: 6px; padding: 9px 12px; margin-bottom: 9px; break-inside: avoid;
  }}
  .page-break {{ page-break-before: always; }}
</style>
</head>
<body>

<div class="hero">
  <span class="pill">Technical Handbook &mdash; Cell by Cell</span>
  <h1>CineMine Code Walkthrough</h1>
  <p>A complete line-by-line guide to every code cell in <code>notebook/CineMine.ipynb</code>, the <code>src/</code> functions called under the hood, and the Streamlit app (<code>app.py</code>).</p>
  <div class="team-strip">Team: Youssef Zein &nbsp;&bull;&nbsp; Hady Hesham &nbsp;&bull;&nbsp; Mohammed Sherif &nbsp;&bull;&nbsp; Mohammed Saber</div>
</div>

<h2>Notebook Map (<code>notebook/CineMine.ipynb</code> &mdash; 32 Cells Total)</h2>
<p>Our notebook contains <strong>12 Python code cells</strong> and <strong>20 Markdown narrative cells</strong>. Every heavy algorithm lives cleanly in <code>src/*.py</code> so the notebook stays readable and shares the exact same logic with <code>run_pipeline.py</code> and <code>app.py</code>.</p>
{_tbl(["Cell", "Type", "First Line / Section"], map_rows)}

<div class="page-break"></div>
<h2>Cell-by-Cell Walkthrough (All 12 Code Cells)</h2>
{''.join(blocks)}

<div class="page-break"></div>
<h2>Bonus: How <code>app.py</code> (Streamlit GUI) Works Block by Block</h2>
<p><code>app.py</code> wraps the exact same <code>src/</code> modules into an interactive web app runnable with <code>.venv/bin/streamlit run app.py</code>. Here is the architecture in plain words:</p>

<div class="app-box"><h3>1. Caching Helpers (<code>@st.cache_data</code> &amp; <code>@st.cache_resource</code>)</h3>
<p><code>load_default_dataset()</code> runs <code>clean_and_preprocess</code> once and caches the cleaned tables in memory so switching tabs is instant. <code>build_default_recommender_bundle()</code> caches the K-Means clusters, Apriori rules, and a fast <code>HistGradientBoosting</code> model (up to 250k rows) so the Recommend tab responds immediately without retraining every click.</p></div>

<div class="app-box"><h3>2. Custom CSV Upload Adapter (<code>prepare_custom_csv_dataset</code>)</h3>
<p>Accepts any CSV with <code>user_id, movie_id, rating</code> (plus optional <code>timestamp</code> and optional movies CSV). Missing optional columns are filled with safe defaults, and <code>src/preprocessing.py</code> explicitly protects core demographic columns (<code>gender</code>, <code>age_group</code>, <code>occupation</code>) from the constant-column drop so downstream tabs never crash on minimal CSV uploads.</p></div>

<div class="app-box"><h3>3. URL-Synced Sidebar Navigation (<code>st.query_params</code>)</h3>
<p>Six sidebar pages (<code>Data</code>, <code>Outliers</code>, <code>Clustering</code>, <code>Association Rules</code>, <code>Classification</code>, <code>Recommend for Me</code>) sync with <code>?page=...</code> in the URL so pages are bookmarkable and easy to demo (and support <code>?autorun=1</code> for instant initial rendering).</p></div>

<div class="app-box"><h3>4. What Each of the 6 GUI Pages Calls</h3>
<ul>
  <li><strong>Data:</strong> Dataset loader radio (default ML-1M vs CSV upload), KPI metrics, preview table, missingness audit JSON/table, and <code>plot_bar_charts</code> + <code>plot_time_series_control_limits</code>.</li>
  <li><strong>Outliers:</strong> Method dropdown + dynamic parameter slider + 60-bot toggle. Calls <code>detect_*</code> functions from <code>src/outliers.py</code>, prints P/R/F1/AUC, plots score histogram with threshold + bubble scatter + CM/ROC/PR.</li>
  <li><strong>Clustering:</strong> Algorithm dropdown (K-Means / Ward), <code>k</code> slider, scaling dropdown. Computes SSE + Silhouette, Elbow plot, 2D PCA scatter, genre-affinity heatmap, and cluster profiles table.</li>
  <li><strong>Association Rules:</strong> Sliders for <code>min_support</code>, <code>min_confidence</code>, <code>min_lift</code>, and top-N movies. Calls <code>build_basket_matrix</code> + <code>mine_association_rules</code> and displays <code>plot_association_rules_lift</code> + sortable rules table.</li>
  <li><strong>Classification:</strong> Model dropdown (6 models), sample size, test split, scaling toggle, hyperparameter slider. Fits <code>HistoricalStatsEncoder</code> + <code>ColumnTransformer</code> live and includes an expandable full-1M benchmark table from <code>outputs/results_summary.json</code>.</li>
  <li><strong>Recommend for Me:</strong> Existing User ID mode <em>or</em> Cold-Start favorite-movies multiselect. Calls <code>HybridRecommender</code> and shows user cluster card, ranked Top-N table with plain-English reasons, and Hybrid Score vs. <code>P(like)</code> bar chart.</li>
</ul></div>

</body>
</html>
"""


def main() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    cells = nb.get("cells", [])

    guide_html = build_team_guide_html(summary)
    _render_pdf(guide_html, "CineMine_Team_Guide")

    walk_html = build_code_walkthrough_html(cells)
    _render_pdf(walk_html, "CineMine_Code_Walkthrough")


if __name__ == "__main__":
    main()
