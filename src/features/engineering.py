"""Query-provider feature engineering and strict zero-leakage preprocessing."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import ASPECT_KEYWORDS
from src.nlp.semantic_retrieval import SemanticRetriever, haversine_km


NUMERIC_FEATURES: tuple[str, ...] = (
    "distance_km",
    "spatial_decay_score",
    "urgent_spatial_decay",
    "availability_score",
    "slot_match",
    "emergency_capable",
    "effective_availability",
    "hourly_rate",
    "price_to_budget_ratio",
    "over_budget_penalty",
    "price_vs_category_median",
    "bayesian_rating",
    "observed_rating_imputed_flag",
    "log_review_count",
    "is_cold_start",
    "is_verified",
    "response_time_mins",
    "response_time_missing",
    "years_experience",
    "years_experience_missing",
    "tfidf_cosine",
    "lsa_cosine",
    "semantic_blend",
    "vader_weighted_mean",
    "vader_recent_std",
    "supervised_sentiment_mean",
    "absa_punctuality_mean",
    "absa_quality_mean",
    "absa_pricing_mean",
    "absa_communication_mean",
    "urgency_x_punctuality",
    "is_urgent",
)

CATEGORICAL_FEATURES: tuple[str, ...] = ("category", "geo_density")


@dataclass
class RankingFeaturePipeline:
    """Zero-leakage feature generator & ColumnTransformer for LTR models."""

    bayesian_prior_weight: float = 8.0
    distance_decay_km: float = 8.0
    global_rating_prior_: float = 3.8
    category_median_rates_: dict[str, float] = field(default_factory=dict)
    aspect_medians_: dict[str, float] = field(default_factory=dict)
    preprocessor_: ColumnTransformer | None = None
    _is_fitted: bool = False

    def build_raw_features(
        self,
        interactions_df: pd.DataFrame,
        providers_df: pd.DataFrame,
        provider_sentiment_df: pd.DataFrame,
        retriever: SemanticRetriever,
        fit_stats: bool = False,
    ) -> pd.DataFrame:
        """Merge tables and engineer domain, spatial, Bayesian, and NLP features."""
        df = interactions_df.merge(providers_df, on="provider_id", how="left")
        df = df.merge(provider_sentiment_df, on="provider_id", how="left")

        if fit_stats:
            valid_ratings = providers_df["observed_avg_rating"].dropna()
            self.global_rating_prior_ = float(valid_ratings.mean()) if len(valid_ratings) else 3.8
            self.category_median_rates_ = (
                providers_df.groupby("category")["hourly_rate"].median().to_dict()
            )
            for aspect in ASPECT_KEYWORDS:
                col = f"absa_{aspect}_mean"
                vals = provider_sentiment_df[col].dropna()
                self.aspect_medians_[col] = float(vals.median()) if len(vals) else 0.0

        # Geospatial features
        dist = haversine_km(
            df["user_lat"].to_numpy(dtype=float),
            df["user_lon"].to_numpy(dtype=float),
            df["latitude"].to_numpy(dtype=float),
            df["longitude"].to_numpy(dtype=float),
        )
        df["distance_km"] = dist
        df["spatial_decay_score"] = np.exp(-dist / self.distance_decay_km)
        urgent = df["is_urgent"].to_numpy(dtype=float)
        df["urgent_spatial_decay"] = np.where(
            urgent > 0.5,
            np.exp(-dist / 4.5),
            df["spatial_decay_score"],
        )

        # Availability & urgency interaction
        slots_series = df["available_slots"].fillna("").astype(str)
        req_slots = df["requested_slot"].fillna("").astype(str)
        df["slot_match"] = [
            1.0 if req in slots.split("|") else 0.0
            for req, slots in zip(req_slots, slots_series)
        ]
        df["emergency_capable"] = [
            1.0 if "emergency_24_7" in slots.split("|") else 0.0
            for slots in slots_series
        ]
        df["effective_availability"] = df["availability_score"] * (0.45 + 0.55 * df["slot_match"])

        # Pricing & budget alignment
        budget = np.maximum(df["max_budget"].to_numpy(dtype=float), 1.0)
        df["price_to_budget_ratio"] = df["hourly_rate"] / budget
        df["over_budget_penalty"] = np.maximum(0.0, df["price_to_budget_ratio"] - 1.0)
        cat_med = df["category"].map(self.category_median_rates_).fillna(df["hourly_rate"].median())
        df["price_vs_category_median"] = df["hourly_rate"] / np.maximum(cat_med, 1.0)

        # Empirical Bayes smoothed rating (handles cold-start providers cleanly)
        rev_cnt = df["review_count"].fillna(0).to_numpy(dtype=float)
        obs_rat = df["observed_avg_rating"].to_numpy(dtype=float)
        df["observed_rating_imputed_flag"] = np.isnan(obs_rat).astype(float)
        obs_rat_safe = np.where(np.isnan(obs_rat), self.global_rating_prior_, obs_rat)

        c_prior = self.bayesian_prior_weight
        df["bayesian_rating"] = (c_prior * self.global_rating_prior_ + rev_cnt * obs_rat_safe) / (
            c_prior + rev_cnt
        )
        df["log_review_count"] = np.log1p(rev_cnt)
        df["is_cold_start"] = (rev_cnt <= 3).astype(float)

        # Missingness indicator features
        df["response_time_missing"] = df["response_time_mins"].isna().astype(float)
        df["years_experience_missing"] = df["years_experience"].isna().astype(float)

        # Semantic query-provider similarity (TF-IDF + LSA)
        tfidf_sim, lsa_sim = retriever.score_query_provider_pairs(
            df["query_text"], df["provider_id"]
        )
        df["tfidf_cosine"] = tfidf_sim
        df["lsa_cosine"] = lsa_sim
        df["semantic_blend"] = 0.45 * tfidf_sim + 0.55 * lsa_sim

        # Urgency x punctuality interaction (fill with training median before multiplying)
        punct_median = self.aspect_medians_.get("absa_punctuality_mean", 0.0)
        punct_filled = df["absa_punctuality_mean"].fillna(punct_median).to_numpy(dtype=float)
        df["urgency_x_punctuality"] = urgent * punct_filled

        return df

    def fit_transform(self, train_feature_df: pd.DataFrame) -> np.ndarray:
        """Fit ColumnTransformer strictly on training data and return transformed matrix."""
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scaler", StandardScaler()),
            ]
        )
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        self.preprocessor_ = ColumnTransformer(
            transformers=[
                ("num", num_pipe, list(NUMERIC_FEATURES)),
                ("cat", cat_pipe, list(CATEGORICAL_FEATURES)),
            ],
            remainder="drop",
        )
        x_mat = self.preprocessor_.fit_transform(train_feature_df)
        self._is_fitted = True
        return np.asarray(x_mat, dtype=float)

    def transform(self, feature_df: pd.DataFrame) -> np.ndarray:
        """Transform validation or test features using training-fitted parameters."""
        if not self._is_fitted or self.preprocessor_ is None:
            raise RuntimeError("RankingFeaturePipeline must be fitted before calling transform.")
        return np.asarray(self.preprocessor_.transform(feature_df), dtype=float)

    def get_feature_names(self) -> list[str]:
        """Return exact feature names aligned with transformed columns."""
        if not self._is_fitted or self.preprocessor_ is None:
            raise RuntimeError("RankingFeaturePipeline must be fitted before get_feature_names.")
        raw_names = self.preprocessor_.get_feature_names_out()
        return [name.replace("num__", "").replace("cat__", "") for name in raw_names]
