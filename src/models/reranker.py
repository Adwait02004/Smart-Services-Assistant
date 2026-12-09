"""Stage 3 Post-Processing: UCB Cold-Start Exploration, MMR Diversity, and Explanations."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_ucb_exploration_bonus(
    review_counts: np.ndarray,
    alpha: float = 0.12,
    total_trials: float | None = None,
) -> np.ndarray:
    """Upper Confidence Bound bonus to mitigate cold-start starvation."""
    counts = np.maximum(review_counts.astype(float), 0.0)
    n_total = float(total_trials) if total_trials is not None else float(np.sum(counts) + len(counts))
    n_total = max(n_total, 2.0)
    return alpha * np.sqrt(np.log(n_total) / (1.0 + counts))


def mmr_rerank(
    relevance_scores: np.ndarray,
    embeddings: np.ndarray,
    top_k: int = 10,
    lambda_mult: float = 0.78,
) -> list[int]:
    """Maximal Marginal Relevance (MMR) re-ranking for diversity-relevance trade-off.

    Args:
        relevance_scores: 1D array of predicted relevance scores for candidates.
        embeddings: 2D L2-normalized embedding matrix of shape (N, D).
        top_k: Number of items to select.
        lambda_mult: Trade-off in [0, 1]; higher prioritizes relevance over diversity.
    Returns:
        Ordered list of selected candidate indices.
    """
    n = len(relevance_scores)
    if n == 0:
        return []
    k = min(top_k, n)

    # Min-max normalize relevance scores to [0, 1] so cosine similarity is on matching scale
    r_min, r_max = float(np.min(relevance_scores)), float(np.max(relevance_scores))
    if r_max - r_min > 1e-9:
        rel_norm = (relevance_scores - r_min) / (r_max - r_min)
    else:
        rel_norm = np.ones_like(relevance_scores, dtype=float)

    sim_matrix = embeddings @ embeddings.T
    selected: list[int] = []
    remaining = list(range(n))

    first = int(np.argmax(rel_norm))
    selected.append(first)
    remaining.remove(first)

    while len(selected) < k and remaining:
        best_idx = remaining[0]
        best_mmr = -np.inf
        for cand in remaining:
            max_sim = float(np.max(sim_matrix[cand, selected]))
            mmr_score = lambda_mult * float(rel_norm[cand]) - (1.0 - lambda_mult) * max_sim
            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_idx = cand
        selected.append(best_idx)
        remaining.remove(best_idx)

    return selected


def format_provider_explanation(
    row: pd.Series,
    top_drivers: list[tuple[str, float]] | None = None,
) -> str:
    """Build a concise, human-readable explanation of why a provider was recommended."""
    parts = [
        f"dist={row['distance_km']:.1f}km",
        f"bayes_rating={row['bayesian_rating']:.2f} ({int(row['review_count'])} revs)",
        f"semantic={row['semantic_blend']:.2f}",
        f"avail_match={int(row['slot_match'])}",
    ]
    if pd.notna(row.get("absa_punctuality_mean")):
        parts.append(f"punctuality_sent={row['absa_punctuality_mean']:+.2f}")
    if top_drivers:
        driver_str = ", ".join(f"{name}:{val:+.2f}" for name, val in top_drivers[:3])
        parts.append(f"top_drivers=[{driver_str}]")
    return " | ".join(parts)
