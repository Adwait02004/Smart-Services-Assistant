"""Unit tests for VADER, ABSA, supervised sentiment classifier, and semantic retrieval."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import PipelineConfig
from src.data.generate_dataset import generate_synthetic_dataset
from src.nlp.semantic_retrieval import SemanticRetriever
from src.nlp.sentiment import (
    SupervisedReviewSentimentModel,
    aggregate_provider_sentiment,
    score_reviews_vader_and_absa,
)


def test_absa_extracts_contrasting_aspect_sentiments() -> None:
    reviews = pd.DataFrame(
        [
            {
                "review_id": "R1",
                "provider_id": "P1",
                "user_rating": 3,
                "review_text": (
                    "Technician arrived very late and kept us waiting. "
                    "However, the repair quality was excellent and fixed the leak cleanly."
                ),
                "days_ago": 10,
                "verified_booking": 1,
                "helpful_votes": 2,
                "sentiment_label": 1,
            }
        ]
    )
    scored = score_reviews_vader_and_absa(reviews)
    assert scored.loc[0, "absa_punctuality"] < 0.0
    assert scored.loc[0, "absa_quality"] > 0.0
    assert np.isnan(scored.loc[0, "absa_pricing"])


def test_supervised_sentiment_and_retrieval() -> None:
    cfg = PipelineConfig(n_providers=48, n_queries=20, candidates_per_query=10, lsa_components=12)
    ds = generate_synthetic_dataset(cfg)
    scored = score_reviews_vader_and_absa(ds.reviews)

    split = int(len(scored) * 0.7)
    train_rev = scored.iloc[:split]
    test_rev = scored.iloc[split:]

    sup = SupervisedReviewSentimentModel(random_state=42).fit(
        train_rev["review_text"], train_rev["sentiment_label"]
    )
    report = sup.evaluate_against_vader(test_rev)
    assert report.supervised_macro_f1 > 0.70

    scored["supervised_polarity"] = sup.predict_polarity_score(scored["review_text"])
    agg = aggregate_provider_sentiment(scored, ds.providers["provider_id"])
    assert len(agg) == len(ds.providers)

    retriever = SemanticRetriever(n_components=12).fit(ds.providers, ds.reviews)
    cands = retriever.retrieve_candidates(
        query_text="burst pipe leaking under kitchen sink",
        user_lat=37.7749,
        user_lon=-122.4194,
        top_k=10,
    )
    assert len(cands) == 10
    assert "plumbing" in cands["category"].head(5).values
