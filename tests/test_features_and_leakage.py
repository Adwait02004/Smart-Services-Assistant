"""Unit tests for feature engineering, Haversine distance, Bayesian smoothing, and zero leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import PipelineConfig
from src.data.generate_dataset import generate_synthetic_dataset
from src.features.engineering import RankingFeaturePipeline
from src.nlp.semantic_retrieval import SemanticRetriever, haversine_km
from src.nlp.sentiment import aggregate_provider_sentiment, score_reviews_vader_and_absa


def test_haversine_known_distance() -> None:
    # SF Downtown (37.7749, -122.4194) to Oakland (~13.5 km)
    d = haversine_km(37.7749, -122.4194, 37.8044, -122.2712)
    assert 12.0 < float(d) < 15.0
    assert float(haversine_km(37.7749, -122.4194, 37.7749, -122.4194)) == pytest.approx(0.0, abs=1e-6)


def test_bayesian_smoothing_cold_start_shrinkage() -> None:
    cfg = PipelineConfig(n_providers=32, n_queries=20, candidates_per_query=10, lsa_components=8)
    ds = generate_synthetic_dataset(cfg)
    scored = score_reviews_vader_and_absa(ds.reviews)
    sent_agg = aggregate_provider_sentiment(scored, ds.providers["provider_id"])
    retriever = SemanticRetriever(n_components=8).fit(ds.providers, ds.reviews)

    pipe = RankingFeaturePipeline(bayesian_prior_weight=10.0)
    feat_df = pipe.build_raw_features(
        ds.interactions, ds.providers, sent_agg, retriever, fit_stats=True
    )

    zero_rev = feat_df[feat_df["review_count"] == 0]
    if not zero_rev.empty:
        assert np.allclose(zero_rev["bayesian_rating"], pipe.global_rating_prior_)
        assert np.all(zero_rev["observed_rating_imputed_flag"] == 1.0)


def test_zero_leakage_scaler_fit_only_on_train() -> None:
    cfg = PipelineConfig(n_providers=40, n_queries=40, candidates_per_query=10, lsa_components=8)
    ds = generate_synthetic_dataset(cfg)
    scored = score_reviews_vader_and_absa(ds.reviews)
    sent_agg = aggregate_provider_sentiment(scored, ds.providers["provider_id"])
    retriever = SemanticRetriever(n_components=8).fit(ds.providers, ds.reviews)

    pipe = RankingFeaturePipeline()
    train_inter = ds.interactions.iloc[:200].copy()
    test_inter = ds.interactions.iloc[200:].copy()

    train_feat = pipe.build_raw_features(train_inter, ds.providers, sent_agg, retriever, fit_stats=True)
    test_feat = pipe.build_raw_features(test_inter, ds.providers, sent_agg, retriever, fit_stats=False)

    X_train = pipe.fit_transform(train_feat)
    prior_before = pipe.global_rating_prior_
    X_test = pipe.transform(test_feat)

    assert X_train.shape[1] == X_test.shape[1]
    assert not np.isnan(X_train).any()
    assert not np.isnan(X_test).any()
    assert pipe.global_rating_prior_ == prior_before
