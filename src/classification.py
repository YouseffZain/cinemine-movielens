"""Classification pipeline with out-of-fold leakage-free feature engineering and model comparison."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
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
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import ALL_GENRES

GENRE_FLAG_COLS: list[str] = [f"genre_{g}" for g in ALL_GENRES]
CAT_COLS: list[str] = ["gender", "age_group", "occupation"]
NUM_COLS: list[str] = [
    "movie_year",
    "u_bias",
    "u_std",
    "u_logcnt",
    "m_bias",
    "m_std",
    "m_logcnt",
    "genre_affinity",
    "svd_dot",
]


class HistoricalStatsEncoder(BaseEstimator, TransformerMixin):
    """Compute leakage-free user/movie biases, genre affinity, and SVD latent dot product.

    During ``fit_transform`` on training data, features for each row are computed
    out-of-fold (5-fold) so the downstream classifier never sees in-sample target
    statistics. During ``transform`` (validation/test/inference), statistics are
    computed from the full training split passed to ``fit``.
    """

    def __init__(self, smoothing: float = 10.0, k_svd: int = 20, oof_folds: int = 5):
        self.smoothing = smoothing
        self.k_svd = k_svd
        self.oof_folds = oof_folds

    def _fit_state(self, X: pd.DataFrame, y: np.ndarray) -> dict[str, Any]:
        df = X[["user_id", "movie_id"] + GENRE_FLAG_COLS].copy()
        df["_y"] = np.asarray(y, dtype=float)
        mu = float(df["_y"].mean())

        u_grp = df.groupby("user_id")["_y"].agg(["count", "mean", "std"])
        m_grp = df.groupby("movie_id")["_y"].agg(["count", "mean", "std"])

        # User x genre residual affinity
        u_mean_series = df["user_id"].map(u_grp["mean"])
        dev = df["_y"] - u_mean_series
        g_num = df[GENRE_FLAG_COLS].mul(dev, axis=0).groupby(df["user_id"]).sum()
        g_den = df[GENRE_FLAG_COLS].groupby(df["user_id"]).sum()
        aff_df = g_num / (g_den + 3.0)

        # Residual matrix TruncatedSVD for collaborative latent signal
        n_users = int(df["user_id"].max()) + 1
        n_items = int(df["movie_id"].max()) + 1
        mat = csr_matrix(
            (dev.to_numpy(), (df["user_id"].to_numpy(dtype=int), df["movie_id"].to_numpy(dtype=int))),
            shape=(n_users, n_items),
        )
        n_comp = min(self.k_svd, max(1, min(mat.shape) - 1))
        svd = TruncatedSVD(n_components=n_comp, random_state=42)
        u_factors = svd.fit_transform(mat)
        v_factors = svd.components_.T

        return {
            "mu": mu,
            "u_cnt": u_grp["count"].to_dict(),
            "u_mean": u_grp["mean"].to_dict(),
            "u_std": u_grp["std"].fillna(0.45).to_dict(),
            "m_cnt": m_grp["count"].to_dict(),
            "m_mean": m_grp["mean"].to_dict(),
            "m_std": m_grp["std"].fillna(0.45).to_dict(),
            "aff_mat": aff_df.reindex(range(n_users)).fillna(0.0).to_numpy(dtype=float),
            "u_factors": u_factors,
            "v_factors": v_factors,
            "n_users": n_users,
            "n_items": n_items,
        }

    def _apply_state(self, X: pd.DataFrame, st: dict[str, Any]) -> pd.DataFrame:
        out = X.copy()
        mu = st["mu"]
        m = self.smoothing

        u_cnt = out["user_id"].map(st["u_cnt"]).fillna(0.0).to_numpy(dtype=float)
        u_mean = out["user_id"].map(st["u_mean"]).fillna(mu).to_numpy(dtype=float)
        out["u_bias"] = (u_cnt * (u_mean - mu)) / (u_cnt + m)
        out["u_std"] = out["user_id"].map(st["u_std"]).fillna(0.45).to_numpy(dtype=float)
        out["u_logcnt"] = np.log1p(u_cnt)

        m_cnt = out["movie_id"].map(st["m_cnt"]).fillna(0.0).to_numpy(dtype=float)
        m_mean = out["movie_id"].map(st["m_mean"]).fillna(mu).to_numpy(dtype=float)
        out["m_bias"] = (m_cnt * (m_mean - mu)) / (m_cnt + m)
        out["m_std"] = out["movie_id"].map(st["m_std"]).fillna(0.45).to_numpy(dtype=float)
        out["m_logcnt"] = np.log1p(m_cnt)

        uids = out["user_id"].to_numpy(dtype=int)
        mids = out["movie_id"].to_numpy(dtype=int)
        valid_u = (uids >= 0) & (uids < st["n_users"])
        valid_m = (mids >= 0) & (mids < st["n_items"])

        # Genre affinity
        g_mat = out[GENRE_FLAG_COLS].to_numpy(dtype=float)
        u_aff = np.zeros((len(out), len(GENRE_FLAG_COLS)), dtype=float)
        u_aff[valid_u] = st["aff_mat"][uids[valid_u]]
        out["genre_affinity"] = (u_aff * g_mat).sum(axis=1) / np.maximum(g_mat.sum(axis=1), 1.0)

        # Latent dot product
        svd_dot = np.zeros(len(out), dtype=float)
        both_valid = valid_u & valid_m
        if np.any(both_valid):
            svd_dot[both_valid] = (
                st["u_factors"][uids[both_valid]] * st["v_factors"][mids[both_valid]]
            ).sum(axis=1)
        out["svd_dot"] = svd_dot

        return out[CAT_COLS + NUM_COLS + GENRE_FLAG_COLS]

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "HistoricalStatsEncoder":
        self.state_ = self._fit_state(X, np.asarray(y, dtype=float))
        return self

    def fit_transform(self, X: pd.DataFrame, y: pd.Series | np.ndarray | None = None) -> pd.DataFrame:
        if y is None:
            raise ValueError("y is required for HistoricalStatsEncoder.fit_transform")
        y_arr = np.asarray(y, dtype=float)
        self.state_ = self._fit_state(X, y_arr)

        if self.oof_folds <= 1:
            return self._apply_state(X, self.state_)

        kf = KFold(n_splits=self.oof_folds, shuffle=True, random_state=42)
        parts: list[pd.DataFrame] = []
        for tr_idx, va_idx in kf.split(X):
            fold_st = self._fit_state(X.iloc[tr_idx], y_arr[tr_idx])
            parts.append(self._apply_state(X.iloc[va_idx], fold_st))
        return pd.concat(parts, axis=0).loc[X.index]

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self._apply_state(X, self.state_)


def prepare_classification_data(
    ratings_clean: pd.DataFrame,
    sample_size: int | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform stratified sampling (optional) and immediate stratified train/test split."""
    if sample_size and sample_size < len(ratings_clean):
        sample_df, _ = train_test_split(
            ratings_clean,
            train_size=sample_size,
            stratify=ratings_clean["liked"],
            random_state=random_state,
        )
    else:
        sample_df = ratings_clean.copy()

    feature_cols = ["user_id", "movie_id"] + CAT_COLS + ["movie_year"] + GENRE_FLAG_COLS
    X = sample_df[feature_cols].reset_index(drop=True)
    y = sample_df["liked"].astype(int).reset_index(drop=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    return X_train, X_test, y_train, y_test


def build_classifier_pipeline(estimator: BaseEstimator, scale: bool = True) -> Pipeline:
    """Build leakage-free preprocessing + classification Pipeline."""
    num_transformer: Any = StandardScaler() if scale else "passthrough"
    col_tf = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
            ("num", num_transformer, NUM_COLS),
            ("genre", "passthrough", GENRE_FLAG_COLS),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("hist_stats", HistoricalStatsEncoder(smoothing=10.0, k_svd=20, oof_folds=5)),
            ("features", col_tf),
            ("clf", estimator),
        ]
    )


def get_classifier_models(random_state: int = 42) -> dict[str, BaseEstimator]:
    """Return baseline and 5 supervised classification estimators."""
    return {
        "Baseline (Majority)": DummyClassifier(strategy="most_frequent"),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.08, max_leaf_nodes=63, random_state=random_state
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=60, max_depth=14, min_samples_leaf=20, max_samples=0.35, n_jobs=-1, random_state=random_state
        ),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=10, min_samples_leaf=50, random_state=random_state
        ),
        "Gaussian Naive Bayes": GaussianNB(),
    }


def run_classification_suite(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    cv_folds: int = 3,
    random_state: int = 42,
) -> dict[str, Any]:
    """Pre-compute OOF features once for speed, run CV on train, and evaluate on test."""
    models = get_classifier_models(random_state=random_state)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    # Fit shared OOF feature encoder once so CV doesn't recompute 5x SVD per model
    encoder = HistoricalStatsEncoder(smoothing=10.0, k_svd=20, oof_folds=5)
    X_tr_feat = encoder.fit_transform(X_train, y_train)
    X_te_feat = encoder.transform(X_test)

    rows: list[dict[str, Any]] = []
    curves: dict[str, dict[str, Any]] = {}
    fitted_pipelines: dict[str, Pipeline] = {}

    for name, est in models.items():
        col_tf = ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
                ("num", StandardScaler(), NUM_COLS),
                ("genre", "passthrough", GENRE_FLAG_COLS),
            ],
            remainder="drop",
        )
        feat_pipe = Pipeline([("features", col_tf), ("clf", est)])

        t0 = time.perf_counter()
        cv_res = cross_validate(
            feat_pipe,
            X_tr_feat,
            y_train,
            cv=cv,
            scoring=["roc_auc", "f1"],
            n_jobs=1,
        )
        feat_pipe.fit(X_tr_feat, y_train)
        fit_time = time.perf_counter() - t0

        y_pred = feat_pipe.predict(X_te_feat)
        y_prob = feat_pipe.predict_proba(X_te_feat)[:, 1]
        cm = confusion_matrix(y_test, y_pred)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        prec_c, rec_c, _ = precision_recall_curve(y_test, y_prob)

        rows.append(
            {
                "model": name,
                "accuracy": float(accuracy_score(y_test, y_pred)),
                "precision": float(precision_score(y_test, y_pred, zero_division=0)),
                "recall": float(recall_score(y_test, y_pred, zero_division=0)),
                "f1": float(f1_score(y_test, y_pred, zero_division=0)),
                "roc_auc": float(roc_auc_score(y_test, y_prob)),
                "pr_auc": float(average_precision_score(y_test, y_prob)),
                "cv_roc_auc_mean": float(np.mean(cv_res["test_roc_auc"])),
                "cv_roc_auc_std": float(np.std(cv_res["test_roc_auc"])),
                "cv_f1_mean": float(np.mean(cv_res["test_f1"])),
                "fit_seconds": round(fit_time, 2),
            }
        )
        curves[name] = {
            "fpr": fpr,
            "tpr": tpr,
            "prec_curve": prec_c,
            "rec_curve": rec_c,
            "cm": cm,
            "y_prob": y_prob,
            "y_pred": y_pred,
        }
        # Wrap shared encoder + fitted feature pipeline so external callers can pass raw X
        fitted_pipelines[name] = Pipeline(
            [("hist_stats", encoder), ("features", feat_pipe.named_steps["features"]), ("clf", feat_pipe.named_steps["clf"])]
        )

    metrics_df = pd.DataFrame(rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    return {
        "metrics": metrics_df,
        "curves": curves,
        "pipelines": fitted_pipelines,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "positive_rate_train": float(y_train.mean()),
        "positive_rate_test": float(y_test.mean()),
    }


def compare_scaling_classifiers(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compare raw (unscaled) vs StandardScaler on Logistic Regression, KNN, and HistGradientBoosting."""
    # Use a 100k stratified subset for KNN scaling demo so brute-force distance stays fast
    if len(X_train) > 80_000:
        X_tr_sub, _, y_tr_sub, _ = train_test_split(
            X_train, y_train, train_size=80_000, stratify=y_train, random_state=random_state
        )
        X_te_sub, _, y_te_sub, _ = train_test_split(
            X_test, y_test, train_size=20_000, stratify=y_test, random_state=random_state
        )
    else:
        X_tr_sub, X_te_sub, y_tr_sub, y_te_sub = X_train, X_test, y_train, y_test

    encoder = HistoricalStatsEncoder(smoothing=10.0, k_svd=20, oof_folds=5)
    X_tr_feat = encoder.fit_transform(X_tr_sub, y_tr_sub)
    X_te_feat = encoder.transform(X_te_sub)

    candidates = {
        "Logistic Regression": lambda: LogisticRegression(max_iter=1000, random_state=random_state),
        "KNN (k=25)": lambda: KNeighborsClassifier(n_neighbors=25, n_jobs=-1),
        "HistGradientBoosting": lambda: HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.1, random_state=random_state
        ),
    }

    rows: list[dict[str, Any]] = []
    for name, factory in candidates.items():
        for scaled in (False, True):
            num_tf: Any = StandardScaler() if scaled else "passthrough"
            col_tf = ColumnTransformer(
                transformers=[
                    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
                    ("num", num_tf, NUM_COLS),
                    ("genre", "passthrough", GENRE_FLAG_COLS),
                ],
                remainder="drop",
            )
            pipe = Pipeline([("features", col_tf), ("clf", factory())])
            pipe.fit(X_tr_feat, y_tr_sub)
            y_pred = pipe.predict(X_te_feat)
            y_prob = pipe.predict_proba(X_te_feat)[:, 1]
            rows.append(
                {
                    "model": name,
                    "scaling": "StandardScaler" if scaled else "Unscaled",
                    "accuracy": float(accuracy_score(y_te_sub, y_pred)),
                    "f1": float(f1_score(y_te_sub, y_pred, zero_division=0)),
                    "roc_auc": float(roc_auc_score(y_te_sub, y_prob)),
                }
            )
    return pd.DataFrame(rows)
