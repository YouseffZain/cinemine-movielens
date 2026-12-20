"""Outlier detection methods for suspicious rater profiles and bot evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.ensemble import IsolationForest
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
)
from sklearn.preprocessing import StandardScaler

OUTLIER_FEATURES: list[str] = [
    "n_ratings",
    "mean_rating",
    "std_rating",
    "active_days",
    "ratings_per_day",
    "pct_5_star",
]


def inject_synthetic_bots(
    user_profiles: pd.DataFrame,
    n_per_type: int = 20,
    random_state: int = 42,
) -> pd.DataFrame:
    """Append synthetic labeled bot profiles to a copy of user_profiles for ROC/PR evaluation."""
    rng = np.random.default_rng(random_state)
    df = user_profiles.copy()
    df["is_bot"] = False
    df["bot_type"] = "normal"

    max_uid = int(df.index.max())
    bot_rows: list[dict[str, Any]] = []
    bot_ids: list[int] = []

    # Type 1: 5-star spam bots (high count in 1-2 days, near 5.0 mean, near-zero std)
    for i in range(n_per_type):
        uid = max_uid + 1 + len(bot_rows)
        n_rat = int(rng.integers(250, 500))
        act_days = float(rng.uniform(1.0, 2.0))
        row = {
            "n_ratings": n_rat,
            "mean_rating": float(rng.uniform(4.85, 5.0)),
            "std_rating": float(rng.uniform(0.0, 0.2)),
            "min_rating": 4,
            "max_rating": 5,
            "active_days": act_days,
            "ratings_per_day": n_rat / act_days,
            "pct_5_star": float(rng.uniform(0.90, 1.0)),
            "pct_1_star": 0.0,
            "is_bot": True,
            "bot_type": "5_star_spam_bot",
        }
        bot_rows.append(row)
        bot_ids.append(uid)

    # Type 2: 1-star review-bomb bots (low mean, low std, rapid bursts)
    for i in range(n_per_type):
        uid = max_uid + 1 + len(bot_rows)
        n_rat = int(rng.integers(150, 400))
        act_days = float(rng.uniform(1.0, 3.0))
        row = {
            "n_ratings": n_rat,
            "mean_rating": float(rng.uniform(1.0, 1.35)),
            "std_rating": float(rng.uniform(0.0, 0.35)),
            "min_rating": 1,
            "max_rating": 2,
            "active_days": act_days,
            "ratings_per_day": n_rat / act_days,
            "pct_5_star": 0.0,
            "pct_1_star": float(rng.uniform(0.80, 1.0)),
            "is_bot": True,
            "bot_type": "1_star_bomb_bot",
        }
        bot_rows.append(row)
        bot_ids.append(uid)

    # Type 3: High-velocity automated scrapers/uniform bots
    for i in range(n_per_type):
        uid = max_uid + 1 + len(bot_rows)
        n_rat = int(rng.integers(700, 1300))
        act_days = float(rng.uniform(1.0, 2.5))
        row = {
            "n_ratings": n_rat,
            "mean_rating": float(rng.uniform(2.8, 3.2)),
            "std_rating": float(rng.uniform(1.35, 1.55)),
            "min_rating": 1,
            "max_rating": 5,
            "active_days": act_days,
            "ratings_per_day": n_rat / act_days,
            "pct_5_star": float(rng.uniform(0.18, 0.22)),
            "pct_1_star": float(rng.uniform(0.18, 0.22)),
            "is_bot": True,
            "bot_type": "high_velocity_bot",
        }
        bot_rows.append(row)
        bot_ids.append(uid)

    bots_df = pd.DataFrame(bot_rows, index=pd.Index(bot_ids, name="user_id"))
    for col in df.columns:
        if col not in bots_df.columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                bots_df[col] = float(df[col].median())
            else:
                bots_df[col] = df[col].mode().iloc[0]

    combined = pd.concat([df, bots_df[df.columns]], axis=0)
    return combined


def detect_std_dev(
    df: pd.DataFrame,
    cols: list[str] | None = None,
    k: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Standard Deviation Method: flag samples beyond mean ± k * std on key features."""
    cols = cols or ["ratings_per_day", "mean_rating", "n_ratings"]
    X = df[cols].to_numpy(dtype=float)
    means = np.mean(X, axis=0)
    stds = np.where(np.std(X, axis=0, ddof=1) == 0, 1.0, np.std(X, axis=0, ddof=1))
    scores = np.max(np.abs(X - means) / stds, axis=1)
    flags = scores > k
    return flags, scores, float(k)


def detect_iqr(
    df: pd.DataFrame,
    cols: list[str] | None = None,
    k: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, float]:
    """IQR Method: flag samples outside Tukey fences [Q1 - k*IQR, Q3 + k*IQR]."""
    cols = cols or OUTLIER_FEATURES
    X = df[cols].to_numpy(dtype=float)
    q1 = np.percentile(X, 25, axis=0)
    q3 = np.percentile(X, 75, axis=0)
    iqr = np.where((q3 - q1) == 0, 1.0, q3 - q1)

    low_exceed = np.maximum(0.0, (q1 - X) / iqr)
    high_exceed = np.maximum(0.0, (X - q3) / iqr)
    scores = np.max(np.maximum(low_exceed, high_exceed), axis=1)
    flags = scores > k
    return flags, scores, float(k)


def detect_zscore(
    df: pd.DataFrame,
    cols: list[str] | None = None,
    threshold: float = 2.5,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Multivariate Z-Score Method: RMS standardized deviation across all profile features."""
    cols = cols or OUTLIER_FEATURES
    X = df[cols].to_numpy(dtype=float)
    means = np.mean(X, axis=0)
    stds = np.where(np.std(X, axis=0, ddof=0) == 0, 1.0, np.std(X, axis=0, ddof=0))
    z_mat = (X - means) / stds
    scores = np.sqrt(np.mean(z_mat ** 2, axis=1))
    flags = scores > threshold
    return flags, scores, float(threshold)


def compute_max_abs_z(df: pd.DataFrame, cols: list[str] | None = None) -> np.ndarray:
    """Compute max |z| per user across outlier features for score distribution plots."""
    cols = cols or OUTLIER_FEATURES
    X = df[cols].to_numpy(dtype=float)
    means = np.mean(X, axis=0)
    stds = np.where(np.std(X, axis=0, ddof=0) == 0, 1.0, np.std(X, axis=0, ddof=0))
    return np.max(np.abs((X - means) / stds), axis=1)


def detect_mahalanobis(
    df: pd.DataFrame,
    cols: list[str] | None = None,
    alpha: float = 0.99,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Mahalanobis distance with regularized covariance and chi-square threshold."""
    cols = cols or OUTLIER_FEATURES
    X = df[cols].to_numpy(dtype=float)
    mu = np.mean(X, axis=0)
    cov = np.cov(X, rowvar=False) + np.eye(X.shape[1]) * 1e-6
    inv_cov = np.linalg.pinv(cov)
    diff = X - mu
    md_sq = np.einsum("ij,jk,ik->i", diff, inv_cov, diff)
    scores = np.sqrt(np.maximum(0.0, md_sq))
    threshold = float(np.sqrt(chi2.ppf(alpha, df=len(cols))))
    flags = scores > threshold
    return flags, scores, threshold


def detect_isolation_forest(
    df: pd.DataFrame,
    cols: list[str] | None = None,
    contamination: float = 0.015,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Isolation Forest anomaly detector on standardized features."""
    cols = cols or OUTLIER_FEATURES
    X = StandardScaler().fit_transform(df[cols].to_numpy(dtype=float))
    iso = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=random_state,
    )
    preds = iso.fit_predict(X)
    scores = -iso.decision_function(X)
    flags = preds == -1
    return flags, scores, 0.0


def evaluate_outlier_methods(df_with_bots: pd.DataFrame) -> dict[str, Any]:
    """Run all 5 outlier methods on bot-injected user profiles and evaluate against is_bot."""
    y_true = df_with_bots["is_bot"].astype(int).to_numpy()
    methods = {
        "Std-Dev (3σ)": detect_std_dev(df_with_bots, k=3.0),
        "IQR (1.5×)": detect_iqr(df_with_bots, k=1.5),
        "Z-Score (RMS)": detect_zscore(df_with_bots, threshold=2.5),
        "Mahalanobis": detect_mahalanobis(df_with_bots, alpha=0.99),
        "Isolation Forest": detect_isolation_forest(df_with_bots, contamination=0.015),
    }

    rows: list[dict[str, Any]] = []
    curves: dict[str, dict[str, Any]] = {}
    scored_df = df_with_bots.copy()

    for name, (flags, scores, thresh) in methods.items():
        y_pred = flags.astype(int)
        cm = confusion_matrix(y_true, y_pred)
        fpr, tpr, _ = roc_curve(y_true, scores)
        prec_curve, rec_curve, _ = precision_recall_curve(y_true, scores)

        rows.append(
            {
                "method": name,
                "threshold": round(float(thresh), 4),
                "flagged_count": int(y_pred.sum()),
                "true_positives": int(((y_pred == 1) & (y_true == 1)).sum()),
                "false_positives": int(((y_pred == 1) & (y_true == 0)).sum()),
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "f1": float(f1_score(y_true, y_pred, zero_division=0)),
                "roc_auc": float(roc_auc_score(y_true, scores)),
                "pr_auc": float(average_precision_score(y_true, scores)),
            }
        )
        curves[name] = {
            "fpr": fpr,
            "tpr": tpr,
            "prec_curve": prec_curve,
            "rec_curve": rec_curve,
            "cm": cm,
            "scores": scores,
            "flags": flags,
            "threshold": thresh,
        }
        col_slug = (
            name.lower()
            .replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
            .replace("×", "")
            .replace("-", "_")
        )
        scored_df[f"score_{col_slug}"] = scores
        scored_df[f"flag_{col_slug}"] = flags

    scored_df["max_abs_z"] = compute_max_abs_z(df_with_bots)
    metrics_df = pd.DataFrame(rows).sort_values("f1", ascending=False).reset_index(drop=True)
    return {"metrics": metrics_df, "curves": curves, "scored_df": scored_df}


def analyze_real_outliers(user_profiles: pd.DataFrame) -> dict[str, Any]:
    """Run outlier detection on real users only (no injected bots) to inspect extreme raters."""
    methods = {
        "Std-Dev (3σ)": detect_std_dev(user_profiles, k=3.0),
        "IQR (1.5×)": detect_iqr(user_profiles, k=1.5),
        "Z-Score (RMS)": detect_zscore(user_profiles, threshold=2.5),
        "Mahalanobis": detect_mahalanobis(user_profiles, alpha=0.99),
        "Isolation Forest": detect_isolation_forest(user_profiles, contamination=0.015),
    }

    summary_rows: list[dict[str, Any]] = []
    scored = user_profiles.copy()
    scored["max_abs_z"] = compute_max_abs_z(user_profiles)

    for name, (flags, scores, thresh) in methods.items():
        summary_rows.append(
            {
                "method": name,
                "flagged_users": int(flags.sum()),
                "flagged_pct": round(float(flags.mean() * 100.0), 2),
                "threshold": round(float(thresh), 4),
            }
        )
        if name == "Mahalanobis":
            scored["mahalanobis_dist"] = scores
            scored["mahalanobis_flag"] = flags
        if name == "Z-Score (RMS)":
            scored["rms_z_score"] = scores
            scored["zscore_flag"] = flags
        if name == "Isolation Forest":
            scored["iforest_score"] = scores
            scored["iforest_flag"] = flags

    top_extreme = scored.sort_values("mahalanobis_dist", ascending=False)[
        ["n_ratings", "mean_rating", "std_rating", "active_days", "ratings_per_day", "pct_5_star", "max_abs_z", "mahalanobis_dist"]
    ].head(15)

    return {
        "summary": pd.DataFrame(summary_rows),
        "scored_real_users": scored,
        "top_extreme_users": top_extreme,
        "mahalanobis_threshold": float(methods["Mahalanobis"][2]),
        "zscore_threshold": float(methods["Z-Score (RMS)"][2]),
    }
