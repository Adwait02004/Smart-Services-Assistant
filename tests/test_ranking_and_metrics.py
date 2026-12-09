"""Unit tests for ranking metrics, MMR diversity, UCB exploration, and LTR models."""

from __future__ import annotations

import numpy as np

from src.evaluation.metrics import (
    average_precision_at_k,
    evaluate_ranking_per_query,
    ndcg_at_k,
    reciprocal_rank,
)
from src.models.rankers import GradientBoostedRanker, PairwiseLogisticRanker, PointwiseRidgeRanker
from src.models.reranker import compute_ucb_exploration_bonus, mmr_rerank


def test_ndcg_mrr_map_exact_values() -> None:
    perfect = np.array([3.0, 2.0, 1.0, 0.0])
    assert np.isclose(ndcg_at_k(perfect, 4), 1.0)
    assert np.isclose(reciprocal_rank(perfect, relevant_threshold=2.0), 1.0)
    assert np.isclose(average_precision_at_k(perfect, 4, relevant_threshold=2.0), 1.0)

    reversed_rel = np.array([0.0, 0.0, 2.0, 3.0])
    assert ndcg_at_k(reversed_rel, 4) < 0.75
    assert np.isclose(reciprocal_rank(reversed_rel, relevant_threshold=2.0), 1.0 / 3.0)


def test_mmr_diversity_penalizes_duplicates() -> None:
    # Items 0 and 1 are identical embeddings with slightly higher relevance than diverse item 2
    rel = np.array([0.95, 0.94, 0.85])
    emb = np.array(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ]
    )
    selected = mmr_rerank(rel, emb, top_k=2, lambda_mult=0.5)
    assert selected == [0, 2]


def test_ucb_cold_start_bonus_monotonic() -> None:
    bonuses = compute_ucb_exploration_bonus(np.array([0, 5, 50]), alpha=0.15, total_trials=100)
    assert bonuses[0] > bonuses[1] > bonuses[2]


def test_ltr_rankers_learn_synthetic_signal() -> None:
    rng = np.random.default_rng(7)
    n_q, c_per_q = 40, 10
    n = n_q * c_per_q
    X = rng.normal(size=(n, 6))
    signal = 1.8 * X[:, 0] - 1.1 * X[:, 1] + 0.6 * X[:, 2]
    y = np.clip(np.round((signal - signal.min()) / (signal.max() - signal.min()) * 3), 0, 3)
    qids = np.repeat([f"Q{i}" for i in range(n_q)], c_per_q)

    ridge = PointwiseRidgeRanker(alpha=1.0).fit(X[:300], y[:300], qids[:300])
    pair = PairwiseLogisticRanker(C=1.0).fit(X[:300], y[:300], qids[:300])
    gbdt = GradientBoostedRanker(max_iter=60).fit(X[:300], y[:300], qids[:300])

    for model in (ridge, pair, gbdt):
        preds = model.predict(X[300:])
        pq = evaluate_ranking_per_query(qids[300:], y[300:], preds)
        assert pq["ndcg@5"].mean() > 0.78
