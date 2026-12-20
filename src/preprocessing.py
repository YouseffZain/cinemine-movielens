"""Data loading, auditing, cleaning, preprocessing, and basket construction for MovieLens 1M."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

AGE_MAP: dict[int, str] = {
    1: "Under 18",
    18: "18-24",
    25: "25-34",
    35: "35-44",
    45: "45-49",
    50: "50-55",
    56: "56+",
}

OCCUPATION_MAP: dict[int, str] = {
    0: "other",
    1: "academic/educator",
    2: "artist",
    3: "clerical/admin",
    4: "college/grad student",
    5: "customer service",
    6: "doctor/health care",
    7: "executive/managerial",
    8: "farmer",
    9: "homemaker",
    10: "K-12 student",
    11: "lawyer",
    12: "programmer",
    13: "retired",
    14: "sales/marketing",
    15: "scientist",
    16: "self-employed",
    17: "technician/engineer",
    18: "tradesman/craftsman",
    19: "unemployed",
    20: "writer",
}

ALL_GENRES: list[str] = [
    "Action",
    "Adventure",
    "Animation",
    "Children's",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
]

USER_NUMERIC_COLS: list[str] = [
    "n_ratings",
    "mean_rating",
    "std_rating",
    "min_rating",
    "max_rating",
    "active_days",
    "ratings_per_day",
    "pct_5_star",
    "pct_1_star",
]

_TITLE_YEAR_RE = re.compile(r"^(.*?)\s*\((\d{4})\)\s*$")
_TRAILING_ARTICLE_RE = re.compile(r"^(.*),\s*(The|A|An)$", re.IGNORECASE)


def load_raw_data(data_dir: str | Path = "data/ml-1m") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load MovieLens 1M raw .dat files using ISO-8859-1 encoding."""
    base = Path(data_dir)
    ratings = pd.read_csv(
        base / "ratings.dat",
        sep="::",
        engine="python",
        names=["user_id", "movie_id", "rating", "timestamp"],
        encoding="ISO-8859-1",
        dtype={"user_id": "int32", "movie_id": "int32", "rating": "int8", "timestamp": "int64"},
    )
    users = pd.read_csv(
        base / "users.dat",
        sep="::",
        engine="python",
        names=["user_id", "gender", "age_code", "occupation_code", "zip_code"],
        encoding="ISO-8859-1",
        dtype={"user_id": "int32", "age_code": "int16", "occupation_code": "int16"},
    )
    movies = pd.read_csv(
        base / "movies.dat",
        sep="::",
        engine="python",
        names=["movie_id", "title", "genres"],
        encoding="ISO-8859-1",
        dtype={"movie_id": "int32"},
    )
    return ratings, users, movies


def inspect_missing(df: pd.DataFrame, name: str = "DataFrame") -> pd.DataFrame:
    """Return missing value counts and percentages per column."""
    missing_count = df.isnull().sum()
    missing_pct = (missing_count / max(len(df), 1)) * 100.0
    out = pd.DataFrame(
        {
            "table": name,
            "column": missing_count.index,
            "missing_count": missing_count.values,
            "missing_pct": np.round(missing_pct.values, 4),
        }
    )
    return out


def _normalize_title(raw_title: str) -> tuple[str, float]:
    """Strip whitespace, extract release year, and move trailing articles to front."""
    cleaned = str(raw_title).strip()
    match = _TITLE_YEAR_RE.match(cleaned)
    if match:
        title_body = match.group(1).strip()
        year = float(match.group(2))
    else:
        title_body = cleaned
        year = np.nan

    art_match = _TRAILING_ARTICLE_RE.match(title_body)
    if art_match:
        main_part = art_match.group(1).strip()
        article = art_match.group(2).capitalize()
        title_body = f"{article} {main_part}"

    return title_body, year


def _normalize_zip(val: Any) -> str:
    """Normalize zip code whitespace and detect non-5-digit formats."""
    s = str(val).strip()
    if "-" in s:
        s = s.split("-", 1)[0].strip()
    return s


def clean_and_preprocess(
    ratings_raw: pd.DataFrame,
    users_raw: pd.DataFrame,
    movies_raw: pd.DataFrame,
) -> dict[str, Any]:
    """Run all Part 2 cleaning, imputation, encoding, scaling, and tidy-table creation."""
    audit: dict[str, Any] = {}

    # 1. Raw missingness inspection
    audit["raw_shapes"] = {
        "ratings": list(ratings_raw.shape),
        "users": list(users_raw.shape),
        "movies": list(movies_raw.shape),
    }
    audit["raw_missing"] = pd.concat(
        [
            inspect_missing(ratings_raw, "ratings"),
            inspect_missing(users_raw, "users"),
            inspect_missing(movies_raw, "movies"),
        ],
        ignore_index=True,
    )

    ratings = ratings_raw.copy()
    users = users_raw.copy()
    movies = movies_raw.copy()

    # 2. Strip whitespace & normalize categories/strings
    users["gender_raw"] = users["gender"].astype(str)
    users["gender"] = (
        users["gender"].astype(str).str.strip().str.upper().map({"M": "male", "F": "female"})
    )
    users["zip_code"] = users["zip_code"].astype(str).str.strip()
    non_5_digit_zips = int((~users["zip_code"].str.match(r"^\d{5}$")).sum())
    users["zip_prefix"] = users["zip_code"].apply(_normalize_zip)
    users["age_group"] = users["age_code"].map(AGE_MAP)
    users["occupation"] = users["occupation_code"].map(OCCUPATION_MAP).str.strip().str.lower()

    movies["title_raw"] = movies["title"].astype(str)
    movies["genres"] = movies["genres"].astype(str).str.strip()
    parsed_titles = movies["title"].apply(_normalize_title)
    movies["title_clean"] = parsed_titles.apply(lambda x: x[0])
    movies["year"] = parsed_titles.apply(lambda x: x[1])
    movies["display_title"] = np.where(
        movies["year"].notna(),
        movies["title_clean"] + " (" + movies["year"].fillna(0).astype(int).astype(str) + ")",
        movies["title_clean"],
    )

    trailing_article_count = int(
        movies["title"].str.contains(r",\s*(?:The|A|An)\s*\(\d{4}\)", regex=True).sum()
    )
    audit["string_normalization"] = {
        "non_5_digit_zip_codes": non_5_digit_zips,
        "trailing_article_titles_fixed": trailing_article_count,
        "gender_values_after": users["gender"].value_counts(dropna=False).to_dict(),
    }

    # 3. Duplicate detection and removal
    dup_ratings_exact = int(ratings.duplicated().sum())
    dup_ratings_pair = int(ratings.duplicated(subset=["user_id", "movie_id"]).sum())
    dup_users = int(users.duplicated(subset=["user_id"]).sum())
    dup_movies = int(movies.duplicated(subset=["movie_id"]).sum())
    dup_movie_titles = int(movies.duplicated(subset=["title_clean", "year"]).sum())

    ratings = ratings.drop_duplicates(subset=["user_id", "movie_id"]).reset_index(drop=True)
    users = users.drop_duplicates(subset=["user_id"]).reset_index(drop=True)
    movies = movies.drop_duplicates(subset=["movie_id"]).reset_index(drop=True)

    audit["duplicates"] = {
        "ratings_exact": dup_ratings_exact,
        "ratings_user_movie_pair": dup_ratings_pair,
        "users_id": dup_users,
        "movies_id": dup_movies,
        "movies_same_title_year": dup_movie_titles,
    }

    # 4. Data-error-only outlier filtering (keep valid unusual raters)
    # Timestamp bounds for MovieLens 1M: 2000-01-01 to 2004-01-01
    ts_min = pd.Timestamp("2000-01-01").timestamp()
    ts_max = pd.Timestamp("2004-01-01").timestamp()

    invalid_rating = ~ratings["rating"].between(1, 5)
    invalid_ts = ~ratings["timestamp"].between(ts_min, ts_max)
    invalid_year = movies["year"].notna() & ~movies["year"].between(1900, 2003)

    # Pre-cleaning numeric snapshot for before/after box plots
    pre_rating_stats = ratings.groupby("user_id")["rating"].agg(
        n_ratings="count", mean_rating="mean"
    )
    pre_cleaning_numeric = {
        "user_n_ratings": pre_rating_stats["n_ratings"].copy(),
        "user_mean_rating": pre_rating_stats["mean_rating"].copy(),
        "movie_year": movies["year"].dropna().copy(),
    }

    ratings = ratings.loc[~(invalid_rating | invalid_ts)].reset_index(drop=True)
    if invalid_year.any():
        movies.loc[invalid_year, "year"] = np.nan

    # Drop irrelevant ID-like / redundant columns from users
    dropped_irrelevant_cols = ["zip_code", "zip_prefix", "gender_raw"]
    users_clean = users.drop(columns=dropped_irrelevant_cols).copy()

    # Check for constant columns across users_clean and ratings
    # Protect core demographic schema columns so downstream encoders remain valid on minimal custom CSVs
    protected_user_cols = {"user_id", "gender", "age_code", "age_group", "occupation_code", "occupation"}
    constant_cols_users = [
        c for c in users_clean.columns
        if c not in protected_user_cols and users_clean[c].nunique(dropna=False) <= 1
    ]
    constant_cols_ratings = [
        c for c in ratings.columns
        if c not in {"user_id", "movie_id", "rating", "timestamp"} and ratings[c].nunique(dropna=False) <= 1
    ]
    if constant_cols_users:
        users_clean = users_clean.drop(columns=constant_cols_users)
    if constant_cols_ratings:
        ratings = ratings.drop(columns=constant_cols_ratings)

    audit["error_filtering"] = {
        "invalid_ratings_dropped": int(invalid_rating.sum()),
        "invalid_timestamps_dropped": int(invalid_ts.sum()),
        "invalid_movie_years_nulled": int(invalid_year.sum()),
        "dropped_irrelevant_columns": dropped_irrelevant_cols,
        "constant_columns_dropped": constant_cols_users + constant_cols_ratings,
    }

    # 5. Multi-hot encode 18 genres on movies_clean
    movies_clean = movies.drop(columns=["title_raw"]).copy()
    genre_sets = movies_clean["genres"].str.split("|").apply(set)
    for g in ALL_GENRES:
        movies_clean[f"genre_{g}"] = genre_sets.apply(lambda s, gg=g: int(gg in s)).astype("int8")

    # Memory-friendly dtypes for repeated string columns
    for col in ("title_clean", "display_title", "genres"):
        if col in movies_clean.columns:
            movies_clean[col] = movies_clean[col].astype("category")
    for col in ("gender", "age_group", "occupation"):
        if col in users_clean.columns:
            users_clean[col] = users_clean[col].astype("category")

    # 6. Movie profiles (left join reveals real missing stats for unrated movies!)
    movie_agg = (
        ratings.groupby("movie_id")["rating"]
        .agg(n_ratings="count", mean_rating="mean", std_rating="std")
        .reset_index()
    )
    movie_profiles = movies_clean.merge(movie_agg, on="movie_id", how="left")
    movie_missing_after_merge = inspect_missing(movie_profiles, "movie_profiles_merged")
    audit["merged_movie_missing"] = movie_missing_after_merge
    # Unrated movies have NaN in n_ratings, mean_rating, std_rating; std_rating is also NaN when n_ratings==1
    num_impute_cols = ["year", "n_ratings", "mean_rating", "std_rating"]
    median_imputer = SimpleImputer(strategy="median")
    movie_profiles[num_impute_cols] = median_imputer.fit_transform(movie_profiles[num_impute_cols])

    cat_impute_cols = ["gender", "age_group", "occupation"]
    freq_imputer = SimpleImputer(strategy="most_frequent")
    users_clean[cat_impute_cols] = freq_imputer.fit_transform(users_clean[cat_impute_cols])

    audit["imputation_medians"] = {
        col: float(val) for col, val in zip(num_impute_cols, median_imputer.statistics_)
    }
    audit["unrated_movies_count"] = int(movie_profiles["n_ratings"].isna().sum() - 0)

    # 7. Tidy user_profiles (indexed by user_id)
    ratings["datetime"] = pd.to_datetime(ratings["timestamp"].astype("int64"), unit="s")
    ratings["liked"] = (ratings["rating"] >= 4).astype("int8")

    user_agg = ratings.groupby("user_id").agg(
        n_ratings=("rating", "count"),
        mean_rating=("rating", "mean"),
        std_rating=("rating", "std"),
        min_rating=("rating", "min"),
        max_rating=("rating", "max"),
        min_ts=("timestamp", "min"),
        max_ts=("timestamp", "max"),
        pct_5_star=("rating", lambda s: float((s == 5).mean())),
        pct_1_star=("rating", lambda s: float((s == 1).mean())),
    )
    user_agg["std_rating"] = user_agg["std_rating"].fillna(0.0)
    user_agg["active_days"] = np.maximum(1.0, (user_agg["max_ts"] - user_agg["min_ts"]) / 86400.0)
    user_agg["ratings_per_day"] = user_agg["n_ratings"] / user_agg["active_days"]
    user_agg = user_agg.drop(columns=["min_ts", "max_ts"])

    # Compute per-user genre share across the 18 genres (only genre columns needed)
    genre_cols = [f"genre_{g}" for g in ALL_GENRES]
    ratings_with_genres = ratings[["user_id", "movie_id"]].merge(
        movies_clean[["movie_id"] + genre_cols],
        on="movie_id",
        how="left",
    )
    user_genre_means = ratings_with_genres.groupby("user_id")[genre_cols].mean().astype("float32")
    user_genre_means.columns = [f"genre_share_{g}" for g in ALL_GENRES]
    del ratings_with_genres

    user_profiles = (
        users_clean.set_index("user_id")
        .join(user_agg, how="inner")
        .join(user_genre_means, how="inner")
    )

    # 8. Tidy ratings_clean table (joined with user demographics & movie metadata)
    ratings_clean = ratings.merge(
        users_clean[["user_id", "gender", "age_code", "age_group", "occupation_code", "occupation"]],
        on="user_id",
        how="left",
    ).merge(
        movies_clean[["movie_id", "title_clean", "display_title", "year", "genres"] + genre_cols],
        on="movie_id",
        how="left",
    )
    ratings_clean = ratings_clean.rename(columns={"year": "movie_year"})
    # Impute rare missing movie_year if any
    if ratings_clean["movie_year"].isna().any():
        ratings_clean["movie_year"] = ratings_clean["movie_year"].fillna(
            float(movies_clean["year"].median())
        )
    # Downcast to reduce memory (important for Streamlit Community Cloud)
    for col in ("user_id", "movie_id", "age_code", "occupation_code"):
        if col in ratings_clean.columns:
            ratings_clean[col] = pd.to_numeric(ratings_clean[col], errors="coerce").astype("int32")
    for col in ("rating", "liked"):
        if col in ratings_clean.columns:
            ratings_clean[col] = pd.to_numeric(ratings_clean[col], errors="coerce").astype("int8")
    if "timestamp" in ratings_clean.columns:
        ratings_clean["timestamp"] = pd.to_numeric(ratings_clean["timestamp"], errors="coerce").astype("int64")
    if "movie_year" in ratings_clean.columns:
        ratings_clean["movie_year"] = pd.to_numeric(ratings_clean["movie_year"], errors="coerce").astype("float32")
    for col in ("gender", "age_group", "occupation", "title_clean", "display_title", "genres"):
        if col in ratings_clean.columns:
            ratings_clean[col] = ratings_clean[col].astype("category")
    for col in genre_cols:
        if col in ratings_clean.columns:
            ratings_clean[col] = ratings_clean[col].astype("int8")

    post_cleaning_numeric = {
        "user_n_ratings": user_profiles["n_ratings"].copy(),
        "user_mean_rating": user_profiles["mean_rating"].copy(),
        "movie_year": movie_profiles["year"].copy(),
    }

    # 9. Create unscaled, StandardScaler, and MinMaxScaler versions of user numeric features
    X_user_raw = user_profiles[USER_NUMERIC_COLS].astype("float32").copy()
    std_scaler = StandardScaler()
    minmax_scaler = MinMaxScaler()
    X_user_std = pd.DataFrame(
        std_scaler.fit_transform(X_user_raw),
        index=X_user_raw.index,
        columns=X_user_raw.columns,
        dtype="float32",
    )
    X_user_minmax = pd.DataFrame(
        minmax_scaler.fit_transform(X_user_raw),
        index=X_user_raw.index,
        columns=X_user_raw.columns,
        dtype="float32",
    )

    audit["clean_shapes"] = {
        "ratings_clean": list(ratings_clean.shape),
        "users_clean": list(users_clean.shape),
        "movies_clean": list(movies_clean.shape),
        "user_profiles": list(user_profiles.shape),
        "movie_profiles": list(movie_profiles.shape),
    }

    return {
        "ratings_clean": ratings_clean,
        "users_clean": users_clean,
        "movies_clean": movies_clean.set_index("movie_id"),
        "movie_profiles": movie_profiles.set_index("movie_id"),
        "user_profiles": user_profiles,
        "X_user_raw": X_user_raw,
        "X_user_std": X_user_std,
        "X_user_minmax": X_user_minmax,
        "std_scaler": std_scaler,
        "minmax_scaler": minmax_scaler,
        "pre_cleaning_numeric": pre_cleaning_numeric,
        "post_cleaning_numeric": post_cleaning_numeric,
        "audit": audit,
    }


def build_basket_matrix(
    ratings_clean: pd.DataFrame,
    movies_clean: pd.DataFrame,
    top_n: int = 300,
    min_rating: int = 4,
) -> pd.DataFrame:
    """Build a one-hot boolean basket matrix (users x top_n most-rated liked movies)."""
    liked = ratings_clean[ratings_clean["rating"] >= min_rating]
    top_movie_ids = (
        ratings_clean["movie_id"].value_counts().head(top_n).index.tolist()
    )
    liked_top = liked[liked["movie_id"].isin(top_movie_ids)].copy()

    movies_indexed = movies_clean if movies_clean.index.name == "movie_id" else movies_clean.set_index("movie_id")
    title_map = movies_indexed["display_title"].to_dict()
    liked_top["movie_label"] = liked_top["movie_id"].map(title_map)

    basket = (
        liked_top.assign(val=True)
        .pivot_table(
            index="user_id",
            columns="movie_label",
            values="val",
            aggfunc="any",
            fill_value=False,
        )
        .astype(bool)
    )
    return basket
