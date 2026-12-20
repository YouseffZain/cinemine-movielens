"""CineMine: Interactive Streamlit GUI for MovieLens 1M Data Mining & Recommendations.

Run with:
    .venv/bin/streamlit run app.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from scipy.cluster.hierarchy import dendrogram
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from download_data import download_movielens_1m
from src.association import mine_association_rules
from src.classification import (
    CAT_COLS,
    GENRE_FLAG_COLS,
    NUM_COLS,
    HistoricalStatsEncoder,
    prepare_classification_data,
)
from src.clustering import GENRE_SHARE_COLS, build_clustering_matrix, compute_sse, run_clustering_comparison, run_kmeans_sweep
from src.outliers import (
    OUTLIER_FEATURES,
    compute_max_abs_z,
    detect_iqr,
    detect_isolation_forest,
    detect_mahalanobis,
    detect_std_dev,
    detect_zscore,
    inject_synthetic_bots,
)
from src.plots import (
    plot_association_rules_lift,
    plot_bar_charts,
    plot_time_series_control_limits,
)
from src.preprocessing import (
    ALL_GENRES,
    build_basket_matrix,
    clean_and_preprocess,
    load_raw_data,
)
from src.recommender import HybridRecommender

DATA_DIR = PROJECT_ROOT / "data" / "ml-1m"
SUMMARY_PATH = PROJECT_ROOT / "outputs" / "results_summary.json"

PAGES = [
    "Data",
    "Outliers",
    "Clustering",
    "Association Rules",
    "Classification",
    "Recommend for Me",
]

PAGE_LABELS = {
    "Data": "Data",
    "Outliers": "Outliers",
    "Clustering": "Clustering",
    "Association Rules": "Association rules",
    "Classification": "Classification",
    "Recommend for Me": "Recommend for me",
}

# Netflix-inspired "dark room" palette — purple primary, orange accent (matches .streamlit/config.toml)
BRAND_PURPLE = "#8B5CF6"
PURPLE = "#A78BFA"
DEEP_PURPLE = "#7C3AED"
ORANGE = "#FB923C"
ORANGE_DEEP = "#F97316"
SURFACE = "#141414"
SURFACE_RAISED = "#1F1F1F"
HAIRLINE = "#2F2F2F"
MUTED = "#A8A8A8"
CHART_PALETTE = [
    PURPLE,
    ORANGE,
    "#C084FC",
    "#FDBA74",
    BRAND_PURPLE,
    ORANGE_DEEP,
    "#DDD6FE",
    "#EA580C",
    "#6D28D9",
    "#FED7AA",
]
DARK_RC = {
    "figure.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "savefig.edgecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": HAIRLINE,
    "axes.labelcolor": "#FFFFFF",
    "axes.titlecolor": "#FFFFFF",
    "text.color": "#FFFFFF",
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": HAIRLINE,
    "grid.alpha": 0.75,
    "legend.facecolor": SURFACE,
    "legend.edgecolor": HAIRLINE,
    "legend.labelcolor": "#FFFFFF",
    "figure.titlesize": 13,
    "axes.titlesize": 11.5,
}
PURPLE_ORANGE_CMAP = LinearSegmentedColormap.from_list(
    "cine_purple_orange", [DEEP_PURPLE, "#3B1D66", SURFACE, "#7C2D12", ORANGE]
)
PURPLE_ORANGE_SEQ_CMAP = LinearSegmentedColormap.from_list(
    "cine_purple_orange_seq",
    ["#4C1D95", DEEP_PURPLE, PURPLE, "#E879F9", ORANGE, "#FDBA74"],
)


def md_escape(text: str) -> str:
    """Escape plain text (e.g. movie titles) so Markdown shows it literally."""
    return re.sub(r"([\\`*_{}\[\]<>#|$~])", r"\\\1", str(text))


# Scoped visual layer for the Netflix-style design system:
# billboard hero, brand wordmark, sidebar nav, thin progress bars, card hover.
CINEMA_CSS = """
<style>
:root {
  --cm-purple: #8B5CF6;
  --cm-purple-soft: #A78BFA;
  --cm-orange: #FB923C;
  --cm-orange-deep: #F97316;
  --cm-surface: #141414;
  --cm-border: #2F2F2F;
  --cm-muted: #A8A8A8;
}
h1, h2, h3, h4, h5, h6 { letter-spacing: -0.02em; }
p, li { line-height: 1.45; }

/* Billboard hero */
.cm-hero {
  position: relative;
  overflow: hidden;
  border: 1px solid var(--cm-border);
  border-radius: 12px;
  padding: clamp(1.4rem, 2.5vw, 2.15rem) clamp(1.4rem, 3vw, 2.4rem);
  margin: .15rem 0 1.25rem;
  background:
    radial-gradient(120% 170% at 8% 0%, rgba(139, 92, 246, .42) 0%, rgba(139, 92, 246, 0) 56%),
    radial-gradient(130% 170% at 96% 105%, rgba(249, 115, 22, .32) 0%, rgba(249, 115, 22, 0) 58%),
    linear-gradient(115deg, #050505 0%, #141414 55%, #070707 100%);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, .05), 0 24px 60px rgba(0, 0, 0, .45);
}
.cm-hero::after {
  content: "";
  position: absolute;
  inset: 0;
  background: linear-gradient(90deg, rgba(0, 0, 0, 0) 55%, rgba(0, 0, 0, .35) 100%);
  pointer-events: none;
}
.cm-hero > * { position: relative; z-index: 1; }
.cm-kicker {
  display: flex;
  align-items: center;
  gap: .55rem;
  font-size: .72rem;
  font-weight: 800;
  letter-spacing: .2em;
  text-transform: uppercase;
  color: var(--cm-orange);
  margin-bottom: .55rem;
}
.cm-dot {
  width: 7px;
  height: 7px;
  border-radius: 999px;
  background: linear-gradient(135deg, var(--cm-purple), var(--cm-orange));
  box-shadow: 0 0 14px rgba(251, 146, 60, .85);
}
.cm-hero h1 {
  font-size: clamp(2rem, 4.2vw, 3.2rem);
  line-height: 1.02;
  letter-spacing: -.035em;
  font-weight: 900;
  color: #FFFFFF;
  margin: 0 0 .65rem;
  max-width: 1000px;
}
.cm-hero p {
  color: var(--cm-muted);
  font-size: 1rem;
  line-height: 1.5;
  max-width: 820px;
  margin: 0;
}
.cm-hero p strong { color: #FFFFFF; }
.cm-hero code {
  background: #1F1F1F;
  border: 1px solid var(--cm-border);
  color: var(--cm-orange);
  border-radius: 4px;
  padding: .05rem .35rem;
  font-size: .88em;
}

/* Sidebar wordmark */
.cm-brand-word {
  font-size: 1.55rem;
  font-weight: 900;
  letter-spacing: .16em;
  line-height: 1.1;
  background: linear-gradient(100deg, var(--cm-purple-soft) 0%, var(--cm-purple) 42%, var(--cm-orange) 100%);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
}
.cm-brand-word::after {
  content: "";
  display: inline-block;
  width: 7px;
  height: 7px;
  margin-left: 7px;
  border-radius: 999px;
  background: var(--cm-orange);
  box-shadow: 0 0 12px rgba(251, 146, 60, .9);
  vertical-align: .1em;
}
.cm-brand-tag {
  color: #8C8C8C;
  font-size: .78rem;
  letter-spacing: .01em;
  margin-top: .3rem;
}

/* Sidebar navigation — Netflix-style list */
.st-key-nav [data-testid="stRadioGroup"] { gap: 2px; }
.st-key-nav label[data-testid="stRadioOption"] {
  padding: .55rem .8rem;
  border-radius: 6px;
  transition: background .16s ease, box-shadow .16s ease;
  width: 100%;
}
.st-key-nav label[data-testid="stRadioOption"]:hover { background: #141414; }
.st-key-nav label[data-testid="stRadioOption"][data-selected="true"] {
  background: linear-gradient(90deg, rgba(139, 92, 246, .34), rgba(251, 146, 60, .10));
  box-shadow: inset 3px 0 0 var(--cm-orange);
}
.st-key-nav label[data-testid="stRadioOption"] > div > div:first-child { display: none; }
.st-key-nav label[data-testid="stRadioOption"] p { font-weight: 500; }
.st-key-nav label[data-testid="stRadioOption"][data-selected="true"] p { font-weight: 600; color: #FFFFFF; }
.st-key-nav label[data-testid="stRadioOption"]:focus-within {
  outline: 2px solid var(--cm-orange);
  outline-offset: 2px;
}

/* Selected segmented controls and tabs stay readable on pure black */
button[data-variant="segmented_control"][data-selected="true"] { background: rgba(124, 58, 237, .22); }
button[data-variant="segmented_control"][data-selected="true"] p { color: #FFFFFF; font-weight: 600; }
[role="tab"][aria-selected="true"] p { color: #FFFFFF; font-weight: 600; }

/* Thin, high-contrast progress bars */
div[data-testid="stProgress"] [data-testid="stProgressBarTrack"] {
  height: 5px;
  border-radius: 999px;
  background: #2F2F2F;
  overflow: hidden;
}
div[data-testid="stProgress"] [data-testid="stProgressBarTrack"] > div {
  height: 5px;
  border-radius: 999px;
  background: linear-gradient(90deg, var(--cm-purple), var(--cm-orange));
}

/* Layered cards: #141414 surfaces floating on the pure-black room */
div[data-testid="stVerticalBlock"][class*="st-key-card-"],
div[data-testid="stMetric"] {
  background-color: var(--cm-surface);
}

/* Content-card hover: smooth lift + brand glow */
div[data-testid="stVerticalBlock"][class*="st-key-card-rec-pick"] {
  transition: transform .22s ease, border-color .22s ease, box-shadow .22s ease;
  will-change: transform;
}
div[data-testid="stVerticalBlock"][class*="st-key-card-rec-pick"]:hover {
  transform: translateY(-3px) scale(1.012);
  border-color: rgba(139, 92, 246, .85) !important;
  box-shadow: 0 16px 38px rgba(0, 0, 0, .55), 0 0 0 1px rgba(251, 146, 60, .22);
}
.cm-rank {
  font-size: .72rem;
  font-weight: 800;
  letter-spacing: .16em;
  text-transform: uppercase;
  color: var(--cm-orange);
  margin-bottom: .3rem;
}
.cm-rank span { color: var(--cm-purple-soft); }
</style>
"""

BRAND_HTML = """
<div class="cm-brand">
  <div class="cm-brand-word">CINEMINE</div>
  <div class="cm-brand-tag">MovieLens 1M · Data mining &amp; recommender</div>
</div>
"""


def render_hero(kicker: str, title: str, subtitle_html: str) -> None:
    """Render the billboard hero that opens each page."""
    st.html(
        f"""
        <section class="cm-hero" aria-labelledby="cm-page-title">
          <div class="cm-kicker"><span class="cm-dot"></span>{kicker}</div>
          <h1 id="cm-page-title">{title}</h1>
          <p>{subtitle_html}</p>
        </section>
        """
    )


st.set_page_config(
    page_title="CineMine — MovieLens Data Mining & Recommender",
    page_icon=":material/movie:",
    layout="wide",
    initial_sidebar_state="expanded",
)

sns.set_theme(style="darkgrid", context="notebook", palette=CHART_PALETTE, rc=DARK_RC)
st.html(CINEMA_CSS)


@st.cache_data(show_spinner=False)
def load_summary_json() -> dict[str, Any]:
    if SUMMARY_PATH.exists():
        return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    return {}


@st.cache_data(show_spinner="Loading and preprocessing MovieLens 1M...")
def load_default_dataset() -> dict[str, Any]:
    ratings_raw, users_raw, movies_raw = load_raw_data(DATA_DIR)
    return clean_and_preprocess(ratings_raw, users_raw, movies_raw)


def prepare_custom_csv_dataset(
    ratings_file: Any,
    movies_file: Any | None = None,
) -> dict[str, Any]:
    """Adapt an uploaded ratings CSV (and optional movies CSV) into the CineMine schema."""
    r_df = pd.read_csv(ratings_file)
    r_df.columns = [c.strip().lower() for c in r_df.columns]

    required = {"user_id", "movie_id", "rating"}
    missing_req = required - set(r_df.columns)
    if missing_req:
        raise ValueError(f"Uploaded ratings CSV is missing required columns: {sorted(missing_req)}")

    r_df = r_df.copy()
    r_df["user_id"] = pd.to_numeric(r_df["user_id"], errors="coerce")
    r_df["movie_id"] = pd.to_numeric(r_df["movie_id"], errors="coerce")
    r_df["rating"] = pd.to_numeric(r_df["rating"], errors="coerce")
    r_df = r_df.dropna(subset=["user_id", "movie_id", "rating"]).copy()
    r_df["user_id"] = r_df["user_id"].astype(int)
    r_df["movie_id"] = r_df["movie_id"].astype(int)

    if "timestamp" not in r_df.columns:
        base_ts = int(pd.Timestamp("2001-01-01").timestamp())
        r_df["timestamp"] = base_ts + np.arange(len(r_df)) * 3600
    else:
        r_df["timestamp"] = pd.to_numeric(r_df["timestamp"], errors="coerce").fillna(
            int(pd.Timestamp("2001-01-01").timestamp())
        ).astype(int)

    r_raw = r_df[["user_id", "movie_id", "rating", "timestamp"]].copy()

    # Build users_raw with defaults if absent
    unique_users = pd.DataFrame({"user_id": sorted(r_raw["user_id"].unique())})
    users_raw = pd.DataFrame(
        {
            "user_id": unique_users["user_id"],
            "gender": "M",
            "age_code": 25,
            "occupation_code": 0,
            "zip_code": "00000",
        }
    )

    if movies_file is not None:
        m_df = pd.read_csv(movies_file)
        m_df.columns = [c.strip().lower() for c in m_df.columns]
        if not {"movie_id", "title"}.issubset(set(m_df.columns)):
            raise ValueError("Optional movies CSV must include at least 'movie_id' and 'title'.")
        if "genres" not in m_df.columns:
            m_df["genres"] = "Drama"
        movies_raw = m_df[["movie_id", "title", "genres"]].copy()
        # Ensure all rated movie IDs exist
        missing_mids = sorted(set(r_raw["movie_id"].unique()) - set(movies_raw["movie_id"].astype(int).unique()))
        if missing_mids:
            extra = pd.DataFrame(
                {
                    "movie_id": missing_mids,
                    "title": [f"Movie {mid} (2000)" for mid in missing_mids],
                    "genres": ["Drama"] * len(missing_mids),
                }
            )
            movies_raw = pd.concat([movies_raw, extra], ignore_index=True)
    else:
        unique_mids = sorted(r_raw["movie_id"].unique())
        movies_raw = pd.DataFrame(
            {
                "movie_id": unique_mids,
                "title": [f"Movie {mid} (2000)" for mid in unique_mids],
                "genres": ["Drama"] * len(unique_mids),
            }
        )

    return clean_and_preprocess(r_raw, users_raw, movies_raw)


@st.cache_resource(show_spinner="Preparing cached recommender assets (clusters, Apriori rules, classifier)...")
def build_default_recommender_bundle(dataset_key: str, _prep: dict[str, Any]) -> dict[str, Any]:
    """Cache clusters, Apriori rules, and a fast classifier pipeline for interactive recommendations."""
    ratings_clean = _prep["ratings_clean"]
    movies_clean = _prep["movies_clean"]
    user_profiles = _prep["user_profiles"]

    clust_res = run_clustering_comparison(user_profiles, k_opt=5, random_state=42)
    basket_df = build_basket_matrix(ratings_clean, movies_clean, top_n=min(300, movies_clean.shape[0]), min_rating=4)
    assoc_res = mine_association_rules(basket_df, min_support=0.10, min_confidence=0.50, max_len=3)

    # Fit fast Logistic Regression + HistGB on up to 250k rows for snappy interactive startup
    sample_n = 250_000 if len(ratings_clean) > 250_000 else None
    X_tr, _, y_tr, _ = prepare_classification_data(ratings_clean, sample_size=sample_n, test_size=0.2, random_state=42)
    encoder = HistoricalStatsEncoder(smoothing=10.0, k_svd=20, oof_folds=3)
    X_tr_feat = encoder.fit_transform(X_tr, y_tr)
    col_tf = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
            ("num", StandardScaler(), NUM_COLS),
            ("genre", "passthrough", GENRE_FLAG_COLS),
        ],
        remainder="drop",
    )
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=63, random_state=42)
    feat_pipe = Pipeline([("features", col_tf), ("clf", clf)])
    feat_pipe.fit(X_tr_feat, y_tr)
    full_pipe = Pipeline([("hist_stats", encoder), ("features", col_tf), ("clf", clf)])

    rec = HybridRecommender(
        ratings_clean=ratings_clean,
        movies_clean=movies_clean,
        clustered_users=clust_res["clustered_users"],
        rules_df=assoc_res["rules"],
        clf_pipeline=full_pipe,
    )
    return {
        "clust_res": clust_res,
        "assoc_res": assoc_res,
        "clf_pipe": full_pipe,
        "recommender": rec,
    }


def get_initial_page() -> str:
    q_page = st.query_params.get("page", "Data")
    if isinstance(q_page, list):
        q_page = q_page[0]
    if q_page in PAGES:
        return q_page
    return "Data"


def is_autorun() -> bool:
    val = st.query_params.get("autorun", "0")
    if isinstance(val, list):
        val = val[0]
    return str(val).lower() in ("1", "true", "yes")


# ---------------------------------------------------------------------------
# Sidebar Navigation & Data Source Status
# ---------------------------------------------------------------------------
st.sidebar.html(BRAND_HTML)

default_page = get_initial_page()
selected_page = st.sidebar.radio(
    "Navigate",
    options=PAGES,
    index=PAGES.index(default_page),
    format_func=lambda p: PAGE_LABELS[p],
    key="nav",
)
if st.query_params.get("page") != selected_page:
    st.query_params["page"] = selected_page

st.sidebar.space("small")
data_available = all((DATA_DIR / f).exists() for f in ("ratings.dat", "users.dat", "movies.dat"))
dataset_download_error = ""
if not data_available:
    # On a fresh deployment (e.g. Streamlit Community Cloud) the raw dataset is
    # not committed to the repo; download it once from GroupLens on first launch.
    with st.spinner("First launch: downloading MovieLens 1M dataset (~6 MB)..."):
        try:
            download_movielens_1m(PROJECT_ROOT)
        except Exception as exc:
            dataset_download_error = str(exc)
    data_available = all((DATA_DIR / f).exists() for f in ("ratings.dat", "users.dat", "movies.dat"))

if "active_data" not in st.session_state:
    st.session_state["active_data"] = None
    st.session_state["dataset_name"] = "None loaded"
    st.session_state["dataset_key"] = "none"

# Auto-load the default dataset once when files are available.
if st.session_state["active_data"] is None and data_available and not st.session_state.get("_default_load_failed"):
    try:
        with st.spinner("Loading MovieLens 1M dataset..."):
            st.session_state["active_data"] = load_default_dataset()
            st.session_state["dataset_name"] = "MovieLens 1M (default)"
            st.session_state["dataset_key"] = "ml1m_default"
    except Exception as exc:
        st.session_state["_default_load_failed"] = True
        st.sidebar.error(f"Could not auto-load dataset: {exc}")

st.sidebar.caption("Active dataset")
st.sidebar.badge(
    st.session_state["dataset_name"],
    color="violet",
    icon=":material/database:",
)
if st.session_state["active_data"] is not None:
    rc = st.session_state["active_data"]["ratings_clean"]
    st.sidebar.caption(f"{len(rc):,} ratings · {rc['user_id'].nunique():,} users · {rc['movie_id'].nunique():,} movies")

st.sidebar.space("small")
st.sidebar.caption("Youssef Zein · Hady Hesham · Mohammed Sherif · Mohammed Saber")


# ---------------------------------------------------------------------------
# Page 1: Data Loading & Exploration
# ---------------------------------------------------------------------------
if selected_page == "Data":
    render_hero(
        "CineMine · Data room",
        "Dataset explorer",
        "Load the default <strong>MovieLens 1M</strong> dataset or upload your own CSV "
        "(<code>user_id, movie_id, rating</code> plus optional <code>timestamp</code>).",
    )

    with st.container(border=True, key="card-data-source"):
        source_mode = st.segmented_control(
            "Data source",
            ["Use default MovieLens 1M", "Upload custom CSV"],
            default="Use default MovieLens 1M",
            required=True,
        ) or "Use default MovieLens 1M"

        if source_mode == "Use default MovieLens 1M":
            if st.button("Load MovieLens 1M dataset", type="primary", icon=":material/play_arrow:", disabled=not data_available):
                st.session_state["active_data"] = load_default_dataset()
                st.session_state["dataset_name"] = "MovieLens 1M (default)"
                st.session_state["dataset_key"] = "ml1m_default"
                st.success("Loaded MovieLens 1M dataset!")
            if not data_available:
                detail = (
                    f"Download error: {dataset_download_error}"
                    if dataset_download_error
                    else "Run `python download_data.py` and reload the app."
                )
                st.error(f"MovieLens 1M files are not available in `data/ml-1m/`. {detail}")
        else:
            col_u1, col_u2 = st.columns(2)
            with col_u1:
                ratings_upload = st.file_uploader("Upload ratings CSV (required)", type=["csv"], key="ratings_csv")
            with col_u2:
                movies_upload = st.file_uploader("Upload movies CSV (optional)", type=["csv"], key="movies_csv")

            if ratings_upload is not None and st.button("Load uploaded CSV", type="primary", icon=":material/upload:"):
                try:
                    custom_prep = prepare_custom_csv_dataset(ratings_upload, movies_upload)
                    st.session_state["active_data"] = custom_prep
                    st.session_state["dataset_name"] = f"Custom CSV ({ratings_upload.name})"
                    st.session_state["dataset_key"] = f"custom_{ratings_upload.name}_{len(custom_prep['ratings_clean'])}"
                    st.success(f"Loaded {len(custom_prep['ratings_clean']):,} ratings from {ratings_upload.name}!")
                except Exception as exc:
                    st.error(f"Could not parse uploaded CSV: {exc}")

    prep = st.session_state["active_data"]
    if prep is None:
        st.info("Load a dataset above to explore the project.", icon=":material/database:")
        st.stop()

    ratings_clean = prep["ratings_clean"]
    user_profiles = prep["user_profiles"]
    movies_clean = prep["movies_clean"]
    audit = prep["audit"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total ratings", f"{len(ratings_clean):,}", border=True, icon=":material/reviews:")
    c2.metric("Unique users", f"{len(user_profiles):,}", border=True, icon=":material/group:")
    c3.metric("Movies in catalog", f"{len(movies_clean):,}", border=True, icon=":material/movie:")
    c4.metric("Liked rate (≥4★)", f"{ratings_clean['liked'].mean() * 100:.2f}%", border=True, icon=":material/favorite:")

    tab_preview, tab_audit, tab_plots = st.tabs(["Preview", "Cleaning & missingness audit", "Exploratory charts"])
    with tab_preview:
        st.subheader("Cleaned ratings preview (first 20 rows)")
        display_cols = [c for c in ["user_id", "movie_id", "display_title", "rating", "liked", "gender", "age_group", "occupation", "genres", "datetime"] if c in ratings_clean.columns]
        st.dataframe(
            ratings_clean[display_cols].head(20),
            width="stretch",
            alt="First 20 cleaned MovieLens ratings with user demographics and movie genres",
        )

    with tab_audit:
        a1, a2 = st.columns(2)
        with a1:
            st.markdown("**Raw missingness audit**")
            st.dataframe(
                audit["raw_missing"],
                width="stretch",
                hide_index=True,
                alt="Raw missing value counts and percentages for ratings, users, and movies tables",
            )
        with a2:
            st.markdown("**Cleaning operations summary**")
            st.json(
                {
                    "duplicates": audit["duplicates"],
                    "string_normalization": audit["string_normalization"],
                    "error_filtering": audit["error_filtering"],
                    "unrated_movies_median_imputed": audit["unrated_movies_count"],
                }
            )

    with tab_plots:
        with st.container(border=True, key="card-data-charts"):
            st.subheader("Rating distribution, top 10 movies & genre counts")
            fig_bar = plot_bar_charts(
                ratings_clean,
                out_dir=None,
                palette={"classes": [PURPLE, ORANGE], "top_movies": PURPLE, "genres": "#FDBA74"},
                edgecolor=SURFACE,
            )
            st.pyplot(
                fig_bar,
                alt="Liked vs not-liked rating counts, top 10 most-rated movies, and total ratings per genre",
            )
            plt.close(fig_bar)

        if ratings_clean["datetime"].nunique() > 10:
            with st.container(border=True, key="card-data-time-series"):
                st.subheader("Weekly rating activity & mean rating (±3σ control limits)")
                fig_ts = plot_time_series_control_limits(
                    ratings_clean,
                    out_dir=None,
                    palette={"weekly": "#C4B5FD", "rolling": ORANGE, "mean": "#FDE68A", "limits": "#FDBA74"},
                )
                st.pyplot(
                    fig_ts,
                    alt="Weekly rating volume and mean rating over time with 4-week rolling mean and ±3σ control limits",
                )
                plt.close(fig_ts)


# ---------------------------------------------------------------------------
# Page 2: Outlier Detection
# ---------------------------------------------------------------------------
elif selected_page == "Outliers":
    render_hero(
        "CineMine · Audience intelligence",
        "Outlier detection",
        "Flag suspicious rater accounts with five anomaly detectors and evaluate them on a labeled synthetic-bot benchmark.",
    )
    prep = st.session_state["active_data"]
    if prep is None:
        st.warning("Please load a dataset on the **Data** page first.")
        st.stop()

    user_profiles = prep["user_profiles"]

    with st.container(border=True, key="card-outlier-controls"):
        col_ctrl1, col_ctrl2, col_ctrl3, col_ctrl4 = st.columns(
            [1.3, 1.2, 1.1, 1.0], vertical_alignment="bottom"
        )
        with col_ctrl1:
            method = st.selectbox(
                "Outlier detection method",
                ["Isolation Forest", "Z-Score (RMS)", "Mahalanobis", "Std-Dev (3σ)", "IQR (1.5×)"],
            )
        with col_ctrl2:
            if method == "Isolation Forest":
                param = st.slider("Contamination rate", 0.005, 0.10, 0.015, 0.005)
            elif method == "Z-Score (RMS)":
                param = st.slider("RMS z-score threshold", 1.5, 4.5, 2.5, 0.1)
            elif method == "Mahalanobis":
                param = st.slider("Chi-square confidence (α)", 0.90, 0.999, 0.99, 0.005)
            elif method == "Std-Dev (3σ)":
                param = st.slider("Sigma multiplier (k)", 1.5, 5.0, 3.0, 0.1)
            else:
                param = st.slider("IQR multiplier (k)", 1.0, 3.5, 1.5, 0.1)
        with col_ctrl3:
            inject_bots = st.toggle(
                "Inject bots",
                value=True,
                help="Adds 60 labeled synthetic bot accounts so precision, recall, F1 and AUC can be evaluated.",
            )
        with col_ctrl4:
            run_btn = st.button("Run outlier detection", type="primary", icon=":material/play_arrow:", width="stretch")

    if run_btn or is_autorun():
        df_eval = inject_synthetic_bots(user_profiles, n_per_type=20, random_state=42) if inject_bots else user_profiles.copy()
        if "is_bot" not in df_eval.columns:
            df_eval["is_bot"] = False

        if method == "Isolation Forest":
            flags, scores, thresh = detect_isolation_forest(df_eval, contamination=float(param))
        elif method == "Z-Score (RMS)":
            flags, scores, thresh = detect_zscore(df_eval, threshold=float(param))
        elif method == "Mahalanobis":
            flags, scores, thresh = detect_mahalanobis(df_eval, alpha=float(param))
        elif method == "Std-Dev (3σ)":
            flags, scores, thresh = detect_std_dev(df_eval, k=float(param))
        else:
            flags, scores, thresh = detect_iqr(df_eval, k=float(param))

        df_eval["anomaly_score"] = scores
        df_eval["flagged"] = flags
        df_eval["max_abs_z"] = compute_max_abs_z(df_eval)

        if inject_bots:
            y_true = df_eval["is_bot"].astype(int).to_numpy()
            y_pred = flags.astype(int)
            prec = precision_score(y_true, y_pred, zero_division=0)
            rec_v = recall_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            roc_auc = roc_auc_score(y_true, scores)
            pr_auc = average_precision_score(y_true, scores)

            with st.grid(6, min_column_width=120):
                st.metric("Flagged", f"{int(y_pred.sum()):,}", border=True)
                st.metric("Precision", f"{prec:.3f}", border=True)
                st.metric("Recall", f"{rec_v:.3f}", border=True)
                st.metric("F1-score", f"{f1:.3f}", border=True)
                st.metric("ROC-AUC", f"{roc_auc:.3f}", border=True)
                st.metric("PR-AUC", f"{pr_auc:.3f}", border=True)
        else:
            with st.grid(3):
                st.metric("Total users", f"{len(df_eval):,}", border=True)
                st.metric("Flagged outliers", f"{int(flags.sum()):,}", border=True)
                st.metric("Flagged %", f"{flags.mean() * 100:.2f}%", border=True)

        p1, p2 = st.columns(2)
        with p1:
            with st.container(border=True, key="card-outlier-hist"):
                fig_h, ax_h = plt.subplots(figsize=(6.8, 4.4))
                sns.histplot(df_eval["anomaly_score"], bins=50, ax=ax_h, color=PURPLE)
                ax_h.axvline(thresh, color=ORANGE, linestyle="--", linewidth=2, label=f"Threshold = {thresh:.3f}")
                ax_h.set_yscale("log")
                ax_h.set_title(f"{method} score distribution (log count)")
                ax_h.set_xlabel("Anomaly score")
                ax_h.legend()
                st.pyplot(
                    fig_h,
                    alt=f"{method} anomaly score histogram with threshold line at {thresh:.3f}",
                )
                plt.close(fig_h)

        with p2:
            with st.container(border=True, key="card-outlier-scatter"):
                fig_s, ax_s = plt.subplots(figsize=(6.8, 4.4))
                normal_pts = df_eval[~df_eval["flagged"]]
                flag_pts = df_eval[df_eval["flagged"]]
                ax_s.scatter(
                    normal_pts["n_ratings"],
                    normal_pts["mean_rating"],
                    s=np.clip(normal_pts["ratings_per_day"] * 2.5, 15, 180),
                    c=PURPLE,
                    alpha=0.45,
                    label="Normal",
                )
                ax_s.scatter(
                    flag_pts["n_ratings"],
                    flag_pts["mean_rating"],
                    s=np.clip(flag_pts["ratings_per_day"] * 2.0, 35, 240),
                    c=ORANGE,
                    alpha=0.9,
                    marker="^",
                    edgecolors=SURFACE,
                    linewidth=0.6,
                    label="Flagged anomaly",
                )
                ax_s.set_title("Volume vs. mean rating (bubble size = ratings/day)")
                ax_s.set_xlabel("n_ratings")
                ax_s.set_ylabel("mean_rating")
                ax_s.legend(loc="lower right")
                st.pyplot(
                    fig_s,
                    alt="Bubble scatter of user rating volume versus mean rating with flagged anomalies highlighted in orange",
                )
                plt.close(fig_s)

        if inject_bots:
            r1, r2, r3 = st.columns(3)
            with r1:
                with st.container(border=True, key="card-outlier-confusion"):
                    cm = confusion_matrix(y_true, y_pred)
                    fig_cm, ax_cm = plt.subplots(figsize=(4.5, 3.8))
                    sns.heatmap(
                        cm,
                        annot=True,
                        fmt="d",
                        cmap=PURPLE_ORANGE_SEQ_CMAP,
                        cbar=False,
                        ax=ax_cm,
                        xticklabels=["Normal", "Bot"],
                        yticklabels=["Normal", "Bot"],
                    )
                    ax_cm.set_title("Confusion matrix")
                    ax_cm.set_xlabel("Predicted")
                    ax_cm.set_ylabel("Actual")
                    st.pyplot(
                        fig_cm,
                        alt=f"Confusion matrix for {method}: {int(cm[1, 1])} bots caught and {int(cm[0, 0])} normal users correctly left unflagged",
                    )
                    plt.close(fig_cm)
            with r2:
                with st.container(border=True, key="card-outlier-roc"):
                    fpr, tpr, _ = roc_curve(y_true, scores)
                    fig_roc, ax_roc = plt.subplots(figsize=(4.8, 3.8))
                    ax_roc.plot(fpr, tpr, linewidth=2.2, color=PURPLE, label=f"AUC = {roc_auc:.3f}")
                    ax_roc.plot([0, 1], [0, 1], "--", color=MUTED, alpha=0.6)
                    ax_roc.set_title("ROC curve")
                    ax_roc.set_xlabel("False positive rate")
                    ax_roc.set_ylabel("True positive rate")
                    ax_roc.legend(loc="lower right")
                    st.pyplot(fig_roc, alt=f"ROC curve for {method} with area under the curve {roc_auc:.3f}")
                    plt.close(fig_roc)
            with r3:
                with st.container(border=True, key="card-outlier-pr"):
                    pc, rc_arr, _ = precision_recall_curve(y_true, scores)
                    fig_pr, ax_pr = plt.subplots(figsize=(4.8, 3.8))
                    ax_pr.plot(rc_arr, pc, linewidth=2.2, color=ORANGE, label=f"AP = {pr_auc:.3f}")
                    ax_pr.set_title("Precision-recall curve")
                    ax_pr.set_xlabel("Recall")
                    ax_pr.set_ylabel("Precision")
                    ax_pr.legend(loc="lower left")
                    st.pyplot(
                        fig_pr,
                        alt=f"Precision-recall curve for {method} with average precision {pr_auc:.3f}",
                    )
                    plt.close(fig_pr)

        st.subheader("Top flagged accounts")
        show_cols = ["n_ratings", "mean_rating", "std_rating", "active_days", "ratings_per_day", "pct_5_star", "anomaly_score", "is_bot"]
        flagged_df = df_eval[df_eval["flagged"]].sort_values("anomaly_score", ascending=False)[show_cols].head(30)
        st.dataframe(
            flagged_df.round(3),
            width="stretch",
            alt=f"Top flagged accounts by {method} anomaly score",
        )
    else:
        st.info("Adjust parameters above and click **Run outlier detection**.", icon=":material/tune:")


# ---------------------------------------------------------------------------
# Page 3: Clustering
# ---------------------------------------------------------------------------
elif selected_page == "Clustering":
    render_hero(
        "CineMine · Taste segments",
        "Audience clustering",
        "Segment users into taste personas with K-Means or Ward hierarchical clustering, then inspect genre affinity and PCA structure.",
    )
    prep = st.session_state["active_data"]
    if prep is None:
        st.warning("Please load a dataset on the **Data** page first.")
        st.stop()

    user_profiles = prep["user_profiles"]

    with st.container(border=True, key="card-cluster-controls"):
        c1, c2, c3, c4 = st.columns(
            [1.2, 1.0, 1.2, 1.0], vertical_alignment="bottom"
        )
        with c1:
            clust_method = st.selectbox("Clustering algorithm", ["K-Means", "Hierarchical (Ward)"])
        with c2:
            k_val = st.slider("Number of clusters (k)", 2, 10, 5)
        with c3:
            scaling_opt = st.selectbox("Feature scaling", ["StandardScaler", "MinMaxScaler", "Unscaled (raw counts)"])
        with c4:
            run_c = st.button("Run clustering", type="primary", icon=":material/play_arrow:", width="stretch")

    if run_c or is_autorun():
        df_log, df_raw = build_clustering_matrix(user_profiles)
        if scaling_opt == "StandardScaler":
            X_mat = StandardScaler().fit_transform(df_log.to_numpy(dtype=float))
        elif scaling_opt == "MinMaxScaler":
            X_mat = MinMaxScaler().fit_transform(df_log.to_numpy(dtype=float))
        else:
            X_mat = df_raw.to_numpy(dtype=float)

        if clust_method == "K-Means":
            model = KMeans(n_clusters=k_val, n_init=10, random_state=42)
            labels = model.fit_predict(X_mat)
            sse = float(model.inertia_)
        else:
            if len(X_mat) > 3500:
                st.caption("Running Ward linkage on a 3,500-user sample for interactive responsiveness.")
                rng = np.random.default_rng(42)
                idx_sub = rng.choice(len(X_mat), size=3500, replace=False)
                X_mat = X_mat[idx_sub]
                user_profiles = user_profiles.iloc[idx_sub].copy()
            agg = AgglomerativeClustering(n_clusters=k_val, linkage="ward")
            labels = agg.fit_predict(X_mat)
            sse = compute_sse(X_mat, labels)

        sil = float(silhouette_score(X_mat, labels, sample_size=min(3000, len(X_mat)), random_state=42))

        with st.grid(3):
            st.metric("Sum of squared errors (SSE)", f"{sse:,.2f}", border=True)
            st.metric("Silhouette score", f"{sil:.4f}", border=True)
            st.metric("Clusters (k)", str(k_val), border=True)

        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(X_mat)
        df_out = user_profiles.copy()
        df_out["cluster"] = labels
        df_out["pca_1"] = coords[:, 0]
        df_out["pca_2"] = coords[:, 1]

        p1, p2 = st.columns(2)
        with p1:
            with st.container(border=True, key="card-cluster-elbow"):
                sweep = run_kmeans_sweep(X_mat, k_range=range(2, min(11, max(3, len(X_mat) // 2))), random_state=42)
                fig_el, ax_el = plt.subplots(figsize=(6.8, 4.4))
                ax_el.plot(sweep["k"], sweep["sse"], marker="o", linewidth=2.2, color=PURPLE)
                ax_el.axvline(k_val, color=ORANGE, linestyle="--", linewidth=1.8, label=f"Selected k={k_val}")
                ax_el.set_title(f"Elbow curve (SSE vs. k) — {scaling_opt}")
                ax_el.set_xlabel("Number of clusters (k)")
                ax_el.set_ylabel("SSE")
                ax_el.legend()
                st.pyplot(
                    fig_el,
                    alt=f"K-Means elbow curve of SSE against number of clusters using {scaling_opt}, with selected k={k_val} highlighted",
                )
                plt.close(fig_el)

        with p2:
            with st.container(border=True, key="card-cluster-scatter"):
                fig_p, ax_p = plt.subplots(figsize=(6.8, 4.4))
                sns.scatterplot(
                    data=df_out,
                    x="pca_1",
                    y="pca_2",
                    hue="cluster",
                    palette=CHART_PALETTE[:k_val],
                    alpha=0.7,
                    s=24,
                    ax=ax_p,
                )
                ax_p.set_title(f"2D PCA projection ({pca.explained_variance_ratio_[0]*100:.1f}% + {pca.explained_variance_ratio_[1]*100:.1f}% variance)")
                ax_p.set_xlabel("PCA 1")
                ax_p.set_ylabel("PCA 2")
                st.pyplot(
                    fig_p,
                    alt=f"Two-dimensional PCA scatter of users colored by {clust_method} cluster assignment",
                )
                plt.close(fig_p)

        # Third visual: Genre affinity heatmap
        profile_summary = df_out.groupby("cluster")[["n_ratings", "mean_rating"] + GENRE_SHARE_COLS].mean()
        profile_summary["user_count"] = df_out.groupby("cluster").size()
        profile_summary["user_pct"] = (profile_summary["user_count"] / len(df_out)) * 100.0

        with st.container(border=True, key="card-cluster-heatmap"):
            fig_hm, ax_hm = plt.subplots(figsize=(11, 5.2))
            heat_data = profile_summary[GENRE_SHARE_COLS].copy()
            heat_data.columns = ALL_GENRES
            heat_centered = heat_data - heat_data.mean(axis=0)
            sns.heatmap(
                heat_centered,
                cmap=PURPLE_ORANGE_CMAP,
                center=0.0,
                annot=True,
                fmt="+.2f",
                annot_kws={"size": 7.5},
                ax=ax_hm,
            )
            ax_hm.set_title("Cluster genre affinity (deviation from average share)")
            ax_hm.set_xlabel("Genre")
            ax_hm.set_ylabel("Cluster")
            ax_hm.tick_params(axis="x", rotation=30)
            st.pyplot(
                fig_hm,
                alt="Heatmap of how much each cluster over- or under-indexes on each of the 18 movie genres",
            )
            plt.close(fig_hm)

        st.subheader("Cluster summary")
        st.dataframe(
            profile_summary[["user_count", "user_pct", "mean_rating", "n_ratings"]].round(3),
            width="stretch",
            alt="Cluster sizes, share of users, mean rating, and average ratings per user",
        )
        st.subheader("Sample user assignments")
        st.dataframe(
            df_out[["cluster", "n_ratings", "mean_rating", "gender", "age_group", "occupation"]].head(25).round(3),
            width="stretch",
            alt="First 25 users with their assigned cluster and rating profile",
        )
    else:
        st.info("Choose clustering settings and click **Run clustering**.", icon=":material/tune:")


# ---------------------------------------------------------------------------
# Page 4: Association Rules (Apriori)
# ---------------------------------------------------------------------------
elif selected_page == "Association Rules":
    render_hero(
        "CineMine · Watch patterns",
        "Association rules",
        "Mine Apriori co-liking patterns — “users who liked X also liked Y” — ranked by support, confidence, and lift.",
    )
    prep = st.session_state["active_data"]
    if prep is None:
        st.warning("Please load a dataset on the **Data** page first.")
        st.stop()

    with st.container(border=True, key="card-assoc-controls"):
        c1, c2, c3, c4, c5 = st.columns(
            [1, 1, 1, 1, 1], vertical_alignment="bottom"
        )
        with c1:
            min_sup = st.slider("Min support", 0.05, 0.25, 0.10, 0.01)
        with c2:
            min_conf = st.slider("Min confidence", 0.30, 0.90, 0.50, 0.05)
        with c3:
            min_lift = st.slider("Min lift filter", 1.0, 3.0, 1.1, 0.1)
        with c4:
            top_n = st.slider("Top-N movies", 100, 400, 300, 50)
        with c5:
            run_a = st.button("Run Apriori", type="primary", icon=":material/play_arrow:", width="stretch")

    if run_a or is_autorun():
        with st.spinner("Building the basket matrix and mining rules with Apriori..."):
            basket_df = build_basket_matrix(
                prep["ratings_clean"],
                prep["movies_clean"],
                top_n=min(top_n, len(prep["movies_clean"])),
                min_rating=4,
            )
            res = mine_association_rules(basket_df, min_support=min_sup, min_confidence=min_conf, max_len=3)
            rules_df = res["rules"]
            if not rules_df.empty:
                rules_df = rules_df[rules_df["lift"] >= min_lift].reset_index(drop=True)

        with st.grid(4):
            st.metric("Basket shape", f"{basket_df.shape[0]:,} × {basket_df.shape[1]}", border=True)
            st.metric("Frequent itemsets", f"{len(res['frequent_itemsets']):,}", border=True)
            st.metric("Filtered rules", f"{len(rules_df):,}", border=True)
            st.metric(
                "Max lift",
                f"{rules_df['lift'].max():.3f}" if not rules_df.empty else "0.000",
                border=True,
            )

        if rules_df.empty:
            st.warning("No rules matched those thresholds. Try lowering `min_support`, `min_confidence`, or `min_lift`.", icon=":material/warning:")
        else:
            with st.container(border=True, key="card-assoc-chart"):
                fig_ar = plot_association_rules_lift(
                    rules_df,
                    top_n=15,
                    out_dir=None,
                    palette={"bars": PURPLE, "cmap": PURPLE_ORANGE_SEQ_CMAP},
                    edgecolor=SURFACE,
                )
                st.pyplot(
                    fig_ar,
                    alt="Top association rules ranked by lift alongside a support versus confidence scatter colored by lift",
                )
                plt.close(fig_ar)

            st.subheader("Extracted association rules (ordered by lift)")
            st.dataframe(
                rules_df[["antecedent_str", "consequent_str", "support", "confidence", "lift"]].head(100).round(4),
                width="stretch",
                hide_index=True,
                alt="Top 100 association rules with antecedents, consequents, support, confidence, and lift",
            )
    else:
        st.info("Configure Apriori parameters and click **Run Apriori**.", icon=":material/tune:")


# ---------------------------------------------------------------------------
# Page 5: Classification
# ---------------------------------------------------------------------------
elif selected_page == "Classification":
    render_hero(
        "CineMine · Prediction",
        "Like prediction",
        "Predict whether a user will like a movie (≥4★) with leakage-free historical user/movie features and six classifier families.",
    )
    prep = st.session_state["active_data"]
    if prep is None:
        st.warning("Please load a dataset on the **Data** page first.")
        st.stop()

    ratings_clean = prep["ratings_clean"]

    with st.container(border=True, key="card-class-controls"):
        c1, c2, c3, c4 = st.columns(
            [1.3, 1.0, 1.0, 1.0], vertical_alignment="bottom"
        )
        with c1:
            model_name = st.selectbox(
                "Classifier",
                ["HistGradientBoosting", "Logistic Regression", "Random Forest", "Decision Tree", "KNN (k=25)", "Gaussian Naive Bayes"],
            )
        with c2:
            sample_lbl = st.selectbox("Training sample size", ["50,000", "100,000", "250,000", "Full Dataset"], index=1)
        with c3:
            test_size = st.slider("Test split size", 0.10, 0.40, 0.20, 0.05)
        with c4:
            use_scaling = st.toggle("Apply StandardScaler", value=True)

        p1, p2 = st.columns([2, 1], vertical_alignment="bottom")
        with p1:
            if model_name == "HistGradientBoosting":
                hp = st.slider("Max iterations (boosting rounds)", 100, 500, 250, 50)
            elif model_name == "Logistic Regression":
                hp = st.select_slider("Regularization C", options=[0.01, 0.1, 0.5, 1.0, 5.0, 10.0], value=1.0)
            elif model_name == "Random Forest":
                hp = st.slider("Max depth", 6, 20, 14, 2)
            elif model_name == "Decision Tree":
                hp = st.slider("Max depth", 4, 20, 10, 1)
            elif model_name == "KNN (k=25)":
                hp = st.slider("Neighbors (k)", 5, 55, 25, 5)
            else:
                hp = None
                st.caption("Gaussian Naive Bayes uses no tunable tree/distance hyperparameter here.")
        with p2:
            run_clf = st.button("Run classification", type="primary", icon=":material/play_arrow:", width="stretch")

    sample_map = {"50,000": 50_000, "100,000": 100_000, "250,000": 250_000, "Full Dataset": None}

    if run_clf or is_autorun():
        s_size = sample_map[sample_lbl]
        if s_size is not None and s_size >= len(ratings_clean):
            s_size = None
        with st.spinner(f"Training {model_name} with 5-fold out-of-fold leakage-free features..."):
            X_tr, X_te, y_tr, y_te = prepare_classification_data(
                ratings_clean, sample_size=s_size, test_size=float(test_size), random_state=42
            )
            encoder = HistoricalStatsEncoder(smoothing=10.0, k_svd=20, oof_folds=3)
            X_tr_f = encoder.fit_transform(X_tr, y_tr)
            X_te_f = encoder.transform(X_te)

            if model_name == "HistGradientBoosting":
                est = HistGradientBoostingClassifier(max_iter=int(hp), learning_rate=0.08, max_leaf_nodes=63, random_state=42)
            elif model_name == "Logistic Regression":
                est = LogisticRegression(C=float(hp), max_iter=1000, random_state=42)
            elif model_name == "Random Forest":
                est = RandomForestClassifier(n_estimators=60, max_depth=int(hp), min_samples_leaf=20, max_samples=0.4, n_jobs=-1, random_state=42)
            elif model_name == "Decision Tree":
                est = DecisionTreeClassifier(max_depth=int(hp), min_samples_leaf=50, random_state=42)
            elif model_name == "KNN (k=25)":
                est = KNeighborsClassifier(n_neighbors=int(hp), n_jobs=-1)
            else:
                est = GaussianNB()

            num_tf: Any = StandardScaler() if use_scaling else "passthrough"
            col_tf = ColumnTransformer(
                transformers=[
                    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
                    ("num", num_tf, NUM_COLS),
                    ("genre", "passthrough", GENRE_FLAG_COLS),
                ],
                remainder="drop",
            )
            pipe = Pipeline([("features", col_tf), ("clf", est)])
            pipe.fit(X_tr_f, y_tr)
            y_pred = pipe.predict(X_te_f)
            y_prob = pipe.predict_proba(X_te_f)[:, 1]

        acc = accuracy_score(y_te, y_pred)
        prec = precision_score(y_te, y_pred, zero_division=0)
        rec_v = recall_score(y_te, y_pred, zero_division=0)
        f1 = f1_score(y_te, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_te, y_prob)
        pr_auc = average_precision_score(y_te, y_prob)

        with st.grid(6, min_column_width=120):
            st.metric("Accuracy", f"{acc:.4f}", border=True)
            st.metric("Precision", f"{prec:.4f}", border=True)
            st.metric("Recall", f"{rec_v:.4f}", border=True)
            st.metric("F1-score", f"{f1:.4f}", border=True)
            st.metric("ROC-AUC", f"{roc_auc:.4f}", border=True)
            st.metric("PR-AUC", f"{pr_auc:.4f}", border=True)

        pl1, pl2 = st.columns(2)
        with pl1:
            with st.container(border=True, key="card-class-confusion"):
                cm = confusion_matrix(y_te, y_pred)
                fig_cm, ax_cm = plt.subplots(figsize=(5.5, 4.2))
                sns.heatmap(
                    cm,
                    annot=True,
                    fmt="d",
                    cmap=PURPLE_ORANGE_CMAP,
                    cbar=False,
                    ax=ax_cm,
                    xticklabels=["Not Liked", "Liked"],
                    yticklabels=["Not Liked", "Liked"],
                )
                ax_cm.set_title(f"{model_name} confusion matrix")
                ax_cm.set_xlabel("Predicted")
                ax_cm.set_ylabel("Actual")
                st.pyplot(
                    fig_cm,
                    alt=f"Confusion matrix for {model_name} showing correctly and incorrectly predicted liked and not-liked test ratings",
                )
                plt.close(fig_cm)
        with pl2:
            with st.container(border=True, key="card-class-roc-pr"):
                fpr, tpr, _ = roc_curve(y_te, y_prob)
                pc, rc_arr, _ = precision_recall_curve(y_te, y_prob)
                fig_rp, ax_rp = plt.subplots(figsize=(5.8, 4.2))
                ax_rp.plot(fpr, tpr, linewidth=2.2, color=PURPLE, label=f"ROC (AUC = {roc_auc:.3f})")
                ax_rp.plot(rc_arr, pc, linewidth=2.2, color=ORANGE, label=f"PR (AP = {pr_auc:.3f})")
                ax_rp.plot([0, 1], [0, 1], ":", color=MUTED, alpha=0.6)
                ax_rp.set_title(f"{model_name} ROC & precision-recall curves")
                ax_rp.set_xlabel("FPR / Recall")
                ax_rp.set_ylabel("TPR / Precision")
                ax_rp.legend(loc="lower left")
                st.pyplot(
                    fig_rp,
                    alt=f"ROC curve with AUC {roc_auc:.3f} and precision-recall curve with average precision {pr_auc:.3f} for {model_name}",
                )
                plt.close(fig_rp)

        st.subheader("Sample test predictions")
        pred_df = pd.DataFrame(
            {
                "user_id": X_te["user_id"].values,
                "movie_id": X_te["movie_id"].values,
                "actual_liked": y_te.values,
                "predicted_liked": y_pred,
                "p_like": np.round(y_prob, 4),
            }
        ).head(30)
        st.dataframe(
            pred_df,
            width="stretch",
            hide_index=True,
            alt=f"First 30 test predictions from {model_name} with actual and predicted liked labels and predicted like probabilities",
            column_config={
                "p_like": st.column_config.ProgressColumn(
                    "P(like)", min_value=0.0, max_value=1.0, format="%.4f", color=ORANGE
                ),
            },
        )

    summary_json = load_summary_json()
    if summary_json.get("classification"):
        with st.expander("Reference: full-dataset benchmark (all 5 models + baseline)", icon=":material/bar_chart:"):
            st.dataframe(
                pd.DataFrame(summary_json["classification"]),
                width="stretch",
                hide_index=True,
                alt="Benchmark metrics for all classifiers and the majority baseline on the full MovieLens 1M dataset",
            )


# ---------------------------------------------------------------------------
# Page 6: Hybrid Recommender
# ---------------------------------------------------------------------------
elif selected_page == "Recommend for Me":
    render_hero(
        "CineMine · For you",
        "Find your next movie",
        "Blends <strong>Apriori association rules</strong>, <strong>K-Means taste segments</strong>, and "
        "<strong>HistGradientBoosting P(like)</strong> re-ranking into one personalized queue.",
    )

    prep = st.session_state["active_data"]
    if prep is None:
        st.warning("Please load a dataset on the **Data** page first.")
        st.stop()

    bundle = build_default_recommender_bundle(st.session_state["dataset_key"], prep)
    rec: HybridRecommender = bundle["recommender"]
    clustered_users: pd.DataFrame = bundle["clust_res"]["clustered_users"]
    movies_clean = prep["movies_clean"]
    ratings_clean = prep["ratings_clean"]

    with st.container(border=True, key="card-rec-controls"):
        r1, r2, r3 = st.columns([2.2, 1.2, 0.9], vertical_alignment="bottom")
        with r1:
            mode = st.segmented_control(
                "Recommendation mode",
                ["Existing user", "Cold start (pick favorites)"],
                default="Existing user",
                required=True,
            ) or "Existing user"
        with r2:
            top_n_rec = st.slider("Number of recommendations", 5, 20, 10)
        with r3:
            go_btn = st.button("Get my picks", type="primary", icon=":material/auto_awesome:", width="stretch")

    recs_df = pd.DataFrame()
    if mode == "Existing user":
        valid_ids = sorted(clustered_users.index.astype(int).tolist())
        uid = st.number_input(
            "User ID",
            min_value=int(valid_ids[0]),
            max_value=int(valid_ids[-1]),
            value=int(valid_ids[0]),
            step=1,
        )
        if go_btn or is_autorun():
            if int(uid) not in clustered_users.index:
                st.error(f"User ID {uid} not found in dataset.")
            else:
                urow = clustered_users.loc[int(uid)]
                u_hist = ratings_clean[(ratings_clean["user_id"] == int(uid)) & (ratings_clean["rating"] >= 4)].sort_values("rating", ascending=False)
                u1, u2, u3 = st.columns([1.5, 0.8, 0.8], vertical_alignment="bottom")
                with u1:
                    with st.container(border=True, height="stretch", key="card-rec-taste"):
                        st.caption("Taste segment")
                        st.markdown(f"### {md_escape(str(urow['segment_name']))}")
                with u2:
                    with st.container(border=True, height="stretch", key="card-rec-count"):
                        st.caption("Ratings count")
                        st.markdown(f"## {int(urow['n_ratings'])}")
                with u3:
                    with st.container(border=True, height="stretch", key="card-rec-mean"):
                        st.caption("Mean rating")
                        st.markdown(f"## {urow['mean_rating']:.2f} ★")
                if not u_hist.empty:
                    with st.expander(f"Movies user {uid} liked ({len(u_hist)} total)", icon=":material/star:"):
                        st.write(", ".join(u_hist["display_title"].head(15).tolist()))
                recs_df = rec.recommend_for_user(int(uid), n=top_n_rec)
    else:
        popular_titles = (
            ratings_clean["display_title"].value_counts().head(250).index.tolist()
        )
        default_favs = [
            t for t in [
                "Star Wars: Episode IV - A New Hope (1977)",
                "The Matrix (1999)",
                "Raiders of the Lost Ark (1981)",
            ]
            if t in popular_titles
        ] or popular_titles[:3]
        with st.container(border=True, key="card-rec-favs"):
            favs = st.multiselect("Pick 3–5 movies you love", options=popular_titles, default=default_favs)
            d1, d2, d3 = st.columns(3)
            with d1:
                g_sel = st.selectbox("Gender (optional)", ["male", "female"])
            with d2:
                age_sel = st.selectbox("Age group (optional)", ["Under 18", "18-24", "25-34", "35-44", "45-49", "50-55", "56+"], index=2)
            with d3:
                occ_sel = st.selectbox("Occupation (optional)", sorted(clustered_users["occupation"].unique().tolist()))
        if go_btn or is_autorun():
            if not favs:
                st.warning("Pick at least one favorite movie!", icon=":material/warning:")
            else:
                recs_df = rec.recommend_from_favorites(
                    favs,
                    user_demo={"gender": g_sel, "age_group": age_sel, "occupation": occ_sel},
                    n=top_n_rec,
                )

    if not recs_df.empty:
        st.subheader(f"Top {len(recs_df)} picks for you")
        st.caption("Ranked by hybrid score — scroll the content row for more picks, then explore the full list below.")

        with st.container(horizontal=True, wrap=False, gap="medium"):
            for rank, (_, row) in enumerate(recs_df.iterrows(), start=1):
                src = str(row["source"])
                if src == "Association Rule":
                    src_color, src_icon = "violet", ":material/hub:"
                elif "Cluster" in src:
                    src_color, src_icon = "orange", ":material/category:"
                else:
                    src_color, src_icon = "gray", ":material/movie:"
                p_like_val = float(row["p_like"])
                hybrid_val = float(row["hybrid_score"])
                with st.container(border=True, width=290, height="stretch", key=f"card-rec-pick-{rank}"):
                    st.html(f'<div class="cm-rank"><span>#{rank}</span> top pick</div>')
                    st.markdown(f"#### {md_escape(row['title'])}")
                    st.caption(str(row["genres"]))
                    st.progress(
                        p_like_val,
                        text=f"Match probability {p_like_val * 100:.0f}% · hybrid score {hybrid_val:.3f}",
                    )
                    st.badge(src, color=src_color, icon=src_icon)
                    st.caption(str(row["reason"]))

        st.markdown("**Full ranked list**")
        st.dataframe(
            recs_df,
            width="stretch",
            hide_index=True,
            alt=f"Top {len(recs_df)} recommended movies with genres, hybrid score, predicted like probability, source, and reason",
            column_order=["title", "genres", "hybrid_score", "p_like", "source", "reason"],
            column_config={
                "title": st.column_config.TextColumn("Title", width=260),
                "genres": st.column_config.TextColumn("Genres", width=130),
                "hybrid_score": st.column_config.ProgressColumn(
                    "Hybrid score", width=125, min_value=0.0, max_value=1.0, format="%.3f", color=ORANGE
                ),
                "p_like": st.column_config.ProgressColumn(
                    "Predicted P(like)", width=140, min_value=0.0, max_value=1.0, format="%.3f", color=BRAND_PURPLE
                ),
                "source": st.column_config.TextColumn("Source", width=135),
                "reason": st.column_config.TextColumn("Why", width=270),
            },
        )

        with st.container(border=True, key="card-rec-chart"):
            fig_rec, ax_rec = plt.subplots(figsize=(10.5, max(4.2, len(recs_df) * 0.42)))
            plot_df = recs_df.iloc[::-1]
            y_pos = np.arange(len(plot_df))
            ax_rec.barh(y_pos - 0.18, plot_df["hybrid_score"], height=0.36, color=PURPLE, label="Hybrid score")
            ax_rec.barh(y_pos + 0.18, plot_df["p_like"], height=0.36, color=ORANGE, label="Predicted P(like)")
            ax_rec.set_yticks(y_pos)
            ax_rec.set_yticklabels(plot_df["title"], fontsize=9)
            ax_rec.set_xlim(0, 1.05)
            ax_rec.set_xlabel("Score")
            ax_rec.set_title("Recommendation ranking: hybrid score vs. classifier P(like)")
            ax_rec.legend(loc="lower right")
            fig_rec.tight_layout()
            st.pyplot(
                fig_rec,
                alt=f"Horizontal bar chart comparing hybrid score and predicted P(like) for the top {len(recs_df)} recommended movies",
            )
            plt.close(fig_rec)
    elif not go_btn and not is_autorun():
        st.info("Click **Get my picks** to generate personalized results.", icon=":material/auto_awesome:")
