"""Hybrid MovieLens recommender combining Apriori, Clustering, and Classification."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.preprocessing import ALL_GENRES

GENRE_FLAG_COLS: list[str] = [f"genre_{g}" for g in ALL_GENRES]


class HybridRecommender:
    """Combines Apriori rules, K-means cluster popularity, and Classifier P(like) re-ranking."""

    def __init__(
        self,
        ratings_clean: pd.DataFrame,
        movies_clean: pd.DataFrame,
        clustered_users: pd.DataFrame,
        rules_df: pd.DataFrame,
        clf_pipeline: Pipeline | None = None,
        bayesian_m: float = 50.0,
    ):
        self.ratings_clean = ratings_clean
        self.movies_clean = (
            movies_clean.copy()
            if movies_clean.index.name == "movie_id"
            else movies_clean.set_index("movie_id")
        )
        self.clustered_users = clustered_users
        self.rules_df = rules_df
        self.clf_pipeline = clf_pipeline
        self.bayesian_m = bayesian_m

        self.title_to_id: dict[str, int] = {
            row["display_title"]: int(mid)
            for mid, row in self.movies_clean.iterrows()
        }
        self.id_to_title: dict[int, str] = {
            int(mid): row["display_title"]
            for mid, row in self.movies_clean.iterrows()
        }

        # Pre-index association rules into plain Python tuples + inverted lookup for fast scoring
        self._rule_records: list[tuple[frozenset[str], list[int], float, str]] = []
        self._ant_to_rule_idx: dict[str, list[int]] = {}
        if not self.rules_df.empty:
            for row in self.rules_df.itertuples(index=False):
                ants = frozenset(row.antecedents)
                cons_ids = [
                    self.title_to_id[c]
                    for c in row.consequents
                    if c in self.title_to_id
                ]
                if not cons_ids or not ants:
                    continue
                strength = float(row.lift * row.confidence)
                reason = (
                    f"Because you liked {', '.join(sorted(ants))} "
                    f"(lift={row.lift:.2f}, conf={row.confidence:.2f})"
                )
                r_idx = len(self._rule_records)
                self._rule_records.append((ants, cons_ids, strength, reason))
                for ant_title in ants:
                    self._ant_to_rule_idx.setdefault(ant_title, []).append(r_idx)

        self._build_cluster_rankings()

    def _build_cluster_rankings(self) -> None:
        """Precompute Bayesian-weighted top movies globally and per user cluster."""
        global_mean = float(self.ratings_clean["rating"].mean())
        m_stats = self.ratings_clean.groupby("movie_id")["rating"].agg(["count", "mean"])
        m_stats["bayes_score"] = (
            (m_stats["count"] * m_stats["mean"] + self.bayesian_m * global_mean)
            / (m_stats["count"] + self.bayesian_m)
        )
        self.global_top = m_stats.sort_values("bayes_score", ascending=False)

        user_cluster_map = self.clustered_users["cluster_kmeans"].to_dict()
        r_clust = self.ratings_clean[["user_id", "movie_id", "rating"]].copy()
        r_clust["cluster"] = r_clust["user_id"].map(user_cluster_map)
        r_clust = r_clust.dropna(subset=["cluster"])
        r_clust["cluster"] = r_clust["cluster"].astype(int)

        self.cluster_tops: dict[int, pd.DataFrame] = {}
        for cid, grp in r_clust.groupby("cluster"):
            c_stats = grp.groupby("movie_id")["rating"].agg(["count", "mean"])
            c_global = float(grp["rating"].mean())
            c_stats["bayes_score"] = (
                (c_stats["count"] * c_stats["mean"] + 25.0 * c_global)
                / (c_stats["count"] + 25.0)
            )
            self.cluster_tops[int(cid)] = c_stats.sort_values("bayes_score", ascending=False)

    def _score_with_classifier(
        self,
        candidate_ids: list[int],
        user_id: int,
        user_demo: dict[str, str],
    ) -> dict[int, float]:
        """Compute P(like) for each candidate movie using the trained classifier pipeline."""
        if self.clf_pipeline is None or not candidate_ids:
            return {mid: 0.5 for mid in candidate_ids}

        sub_movies = self.movies_clean.loc[candidate_ids].reset_index()
        df_query = pd.DataFrame(
            {
                "user_id": user_id,
                "movie_id": sub_movies["movie_id"].to_numpy(),
                "gender": user_demo.get("gender", "male"),
                "age_group": user_demo.get("age_group", "25-34"),
                "occupation": user_demo.get("occupation", "other"),
                "movie_year": sub_movies["year"].fillna(1995.0).to_numpy(),
            }
        )
        for gcol in GENRE_FLAG_COLS:
            df_query[gcol] = sub_movies[gcol].to_numpy()

        probs = self.clf_pipeline.predict_proba(df_query)[:, 1]
        return {int(mid): float(p) for mid, p in zip(sub_movies["movie_id"], probs)}

    def _recommend_core(
        self,
        liked_titles: set[str],
        seen_movie_ids: set[int],
        user_id: int,
        cluster_id: int | None,
        user_demo: dict[str, str],
        n: int = 10,
        use_rules: bool = True,
        use_cluster: bool = True,
        use_classifier: bool = True,
    ) -> pd.DataFrame:
        """Core recommendation scoring combining Rules -> Cluster -> Classifier re-ranking."""
        candidates: dict[int, dict[str, Any]] = {}

        # 1. Apriori Association Rules (via inverted index)
        if use_rules and self._rule_records and liked_titles:
            candidate_rule_ids: set[int] = set()
            for title in liked_titles:
                candidate_rule_ids.update(self._ant_to_rule_idx.get(title, ()))

            for r_idx in candidate_rule_ids:
                ants, cons_ids, strength, reason = self._rule_records[r_idx]
                if ants.issubset(liked_titles):
                    for mid in cons_ids:
                        if mid in seen_movie_ids:
                            continue
                        prev = candidates.get(mid)
                        if prev is None or strength > prev["raw_score"]:
                            candidates[mid] = {
                                "raw_score": strength,
                                "source": "Association Rule",
                                "reason": reason,
                            }

        # 2. Cluster Popularity Fallback
        if use_cluster and len(candidates) < max(n * 3, 30):
            top_table = (
                self.cluster_tops.get(cluster_id, self.global_top)
                if cluster_id is not None
                else self.global_top
            )
            source_lbl = (
                f"Cluster {cluster_id} Popular" if cluster_id is not None else "Global Popular"
            )
            for mid, row in top_table.iterrows():
                mid_int = int(mid)
                if mid_int in seen_movie_ids or mid_int in candidates:
                    continue
                candidates[mid_int] = {
                    "raw_score": float(row["bayes_score"]) / 5.0,
                    "source": source_lbl,
                    "reason": f"Top-rated in {source_lbl} (avg={row['mean']:.2f}, n={int(row['count'])})",
                }
                if len(candidates) >= max(n * 4, 40):
                    break

        # Global backup if still short
        if len(candidates) < n:
            for mid, row in self.global_top.iterrows():
                mid_int = int(mid)
                if mid_int in seen_movie_ids or mid_int in candidates:
                    continue
                candidates[mid_int] = {
                    "raw_score": float(row["bayes_score"]) / 5.0,
                    "source": "Global Popular",
                    "reason": f"Overall popular movie (avg={row['mean']:.2f}, n={int(row['count'])})",
                }
                if len(candidates) >= n * 2:
                    break

        cand_ids = list(candidates.keys())
        if not cand_ids:
            return pd.DataFrame()

        # Normalize raw rule/cluster scores within candidate pool
        raw_vals = np.array([candidates[m]["raw_score"] for m in cand_ids], dtype=float)
        r_min, r_max = raw_vals.min(), raw_vals.max()
        norm_scores = (
            (raw_vals - r_min) / (r_max - r_min) if r_max > r_min else np.ones_like(raw_vals) * 0.5
        )

        # 3. Classifier re-rank
        p_likes = (
            self._score_with_classifier(cand_ids, user_id, user_demo)
            if use_classifier
            else {mid: 0.5 for mid in cand_ids}
        )

        rows: list[dict[str, Any]] = []
        for idx, mid in enumerate(cand_ids):
            p_like = p_likes[mid]
            is_rule = 1.0 if candidates[mid]["source"] == "Association Rule" else 0.0
            final_score = (
                0.50 * p_like + 0.35 * float(norm_scores[idx]) + 0.15 * is_rule
                if use_classifier
                else 0.70 * float(norm_scores[idx]) + 0.30 * is_rule
            )
            mrow = self.movies_clean.loc[mid]
            rows.append(
                {
                    "movie_id": mid,
                    "title": mrow["display_title"],
                    "genres": mrow["genres"],
                    "hybrid_score": round(float(final_score), 4),
                    "p_like": round(float(p_like), 4),
                    "source": candidates[mid]["source"],
                    "reason": candidates[mid]["reason"],
                }
            )

        out = pd.DataFrame(rows).sort_values("hybrid_score", ascending=False).head(n).reset_index(drop=True)
        return out

    def recommend_for_user(self, user_id: int, n: int = 10) -> pd.DataFrame:
        """Recommend top-N unseen movies for an existing MovieLens user."""
        user_hist = self.ratings_clean[self.ratings_clean["user_id"] == user_id]
        seen_ids = set(user_hist["movie_id"].astype(int).tolist())
        liked_titles = set(user_hist[user_hist["rating"] >= 4]["display_title"].tolist())

        if user_id in self.clustered_users.index:
            u_row = self.clustered_users.loc[user_id]
            cluster_id = int(u_row["cluster_kmeans"])
            demo = {
                "gender": str(u_row["gender"]),
                "age_group": str(u_row["age_group"]),
                "occupation": str(u_row["occupation"]),
            }
        else:
            cluster_id = None
            demo = {"gender": "male", "age_group": "25-34", "occupation": "other"}

        return self._recommend_core(
            liked_titles=liked_titles,
            seen_movie_ids=seen_ids,
            user_id=user_id,
            cluster_id=cluster_id,
            user_demo=demo,
            n=n,
        )

    def recommend_from_favorites(
        self,
        favorite_titles: list[str],
        user_demo: dict[str, str] | None = None,
        n: int = 10,
    ) -> pd.DataFrame:
        """Cold-start recommendations given a list of favorite movie titles."""
        liked_set = set(favorite_titles)
        seen_ids = {self.title_to_id[t] for t in liked_set if t in self.title_to_id}
        demo = user_demo or {"gender": "male", "age_group": "25-34", "occupation": "other"}

        # Infer closest cluster by matching favorite movie genres
        cluster_id = None
        if seen_ids:
            fav_genres = self.movies_clean.loc[list(seen_ids), GENRE_FLAG_COLS].mean()
            cluster_means = self.clustered_users.groupby("cluster_kmeans")[
                [f"genre_share_{g}" for g in ALL_GENRES]
            ].mean()
            dists = np.linalg.norm(cluster_means.to_numpy() - fav_genres.to_numpy(), axis=1)
            cluster_id = int(cluster_means.index[int(np.argmin(dists))])

        return self._recommend_core(
            liked_titles=liked_set,
            seen_movie_ids=seen_ids,
            user_id=-1,
            cluster_id=cluster_id,
            user_demo=demo,
            n=n,
        )


def evaluate_recommender(
    ratings_clean: pd.DataFrame,
    movies_clean: pd.DataFrame,
    clustered_users: pd.DataFrame,
    rules_df: pd.DataFrame,
    clf_pipeline: Pipeline,
    n_users: int = 300,
    k: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    """Evaluate Popularity, Cluster-Only, Apriori+Cluster, and Full Hybrid on temporal hold-out."""
    rng = np.random.default_rng(random_state)
    user_counts = ratings_clean["user_id"].value_counts()
    eligible_users = user_counts[user_counts >= 30].index.to_numpy()
    eval_users = rng.choice(eligible_users, size=min(n_users, len(eligible_users)), replace=False)

    # Sort once chronologically
    r_sorted = ratings_clean.sort_values(["user_id", "timestamp"])

    # Split last 10 ratings of eval_users into holdout (training table excludes those rows)
    eval_set = set(eval_users.tolist())
    r_eval = r_sorted[r_sorted["user_id"].isin(eval_set)]
    holdout_idx = r_eval.groupby("user_id").tail(10).index

    test_df = ratings_clean.loc[holdout_idx]
    train_df = ratings_clean.drop(index=holdout_idx)

    rec = HybridRecommender(
        ratings_clean=train_df,
        movies_clean=movies_clean,
        clustered_users=clustered_users,
        rules_df=rules_df,
        clf_pipeline=clf_pipeline,
    )

    strategies = {
        "Popularity Baseline": dict(use_rules=False, use_cluster=False, use_classifier=False),
        "Cluster-Only": dict(use_rules=False, use_cluster=True, use_classifier=False),
        "Apriori + Cluster": dict(use_rules=True, use_cluster=True, use_classifier=False),
        "Full Hybrid (Rules+Cluster+Clf)": dict(use_rules=True, use_cluster=True, use_classifier=True),
    }

    accum = {name: {"prec": [], "hit": []} for name in strategies}
    train_grouped = train_df[train_df["user_id"].isin(eval_set)].groupby("user_id")
    test_grouped = test_df.groupby("user_id")

    for uid in eval_users:
        uid_int = int(uid)
        t_rows = test_grouped.get_group(uid_int)
        relevant = set(t_rows[t_rows["rating"] >= 4]["movie_id"].astype(int).tolist())
        if not relevant:
            continue

        h_rows = train_grouped.get_group(uid_int)
        seen_ids = set(h_rows["movie_id"].astype(int).tolist())
        liked_titles = set(h_rows[h_rows["rating"] >= 4]["display_title"].tolist())
        u_row = clustered_users.loc[uid_int]
        cluster_id = int(u_row["cluster_kmeans"])
        demo = {
            "gender": str(u_row["gender"]),
            "age_group": str(u_row["age_group"]),
            "occupation": str(u_row["occupation"]),
        }

        for s_name, flags in strategies.items():
            recs = rec._recommend_core(
                liked_titles=liked_titles,
                seen_movie_ids=seen_ids,
                user_id=uid_int,
                cluster_id=cluster_id if flags["use_cluster"] else None,
                user_demo=demo,
                n=k,
                use_rules=flags["use_rules"],
                use_cluster=flags["use_cluster"],
                use_classifier=flags["use_classifier"],
            )
            rec_ids = set(recs["movie_id"].astype(int).tolist()) if not recs.empty else set()
            hits = len(rec_ids & relevant)
            accum[s_name]["prec"].append(hits / float(k))
            accum[s_name]["hit"].append(1.0 if hits > 0 else 0.0)

    summary = []
    for s_name, vals in accum.items():
        summary.append(
            {
                "strategy": s_name,
                f"precision_at_{k}": round(float(np.mean(vals["prec"])), 4),
                f"hit_rate_at_{k}": round(float(np.mean(vals["hit"])), 4),
                "n_eval_users": len(vals["prec"]),
            }
        )
    return pd.DataFrame(summary)
