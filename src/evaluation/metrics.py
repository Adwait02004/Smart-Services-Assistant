"""Offline ranking metrics (NDCG@K, MRR, MAP@K, Precision@K), bootstrap CIs, and slices."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd


def dcg_at_k(relevances: np.ndarray, k: int) -> float:
    """Discounted Cumulative Gain using exponential gains (2^rel - 1)."""
    rel = np.asarray(relevances[:k], dtype=float)
    if rel.size == 0:
        return 0.0
    discounts = np.log2(np.arange(2, rel.size + 2))
    gains = np.power(2.0, rel) - 1.0
    return float(np.sum(gains / discounts))


def ndcg_at_k(y_true_sorted: np.ndarray, k: int) -> float:
    """Normalized Discounted Cumulative Gain at K for one ranked list."""
    ideal = np.sort(y_true_sorted)[::-1]
    idcg = dcg_at_k(ideal, k)
    if idcg <= 0.0:
        return 0.0
    return dcg_at_k(y_true_sorted, k) / idcg


def reciprocal_rank(y_true_sorted: np.ndarray, relevant_threshold: float = 2.0) -> float:
    """Reciprocal rank of the first item meeting relevant_threshold."""
    hits = np.where(np.asarray(y_true_sorted) >= relevant_threshold)[0]
    if hits.size == 0:
        return 0.0
    return float(1.0 / (hits[0] + 1))


def average_precision_at_k(
    y_true_sorted: np.ndarray,
    k: int,
    relevant_threshold: float = 2.0,
) -> float:
    """Mean Precision@i over relevant items in top K."""
    rel = (np.asarray(y_true_sorted[:k]) >= relevant_threshold).astype(float)
    total_rel = int(np.sum(np.asarray(y_true_sorted) >= relevant_threshold))
    if total_rel == 0:
        return 0.0
    precisions = np.cumsum(rel) / np.arange(1, rel.size + 1)
    hits = np.sum(precisions * rel)
    return float(hits / min(total_rel, k))


def precision_at_k(
    y_true_sorted: np.ndarray,
    k: int,
    relevant_threshold: float = 2.0,
) -> float:
    """Fraction of top-K recommendations meeting relevant_threshold."""
    top = np.asarray(y_true_sorted[:k])
    if top.size == 0:
        return 0.0
    return float(np.mean(top >= relevant_threshold))


def evaluate_ranking_per_query(
    query_ids: np.ndarray | pd.Series,
    y_true: np.ndarray | pd.Series,
    y_score: np.ndarray | pd.Series,
    relevant_threshold: float = 2.0,
) -> pd.DataFrame:
    """Compute per-query NDCG@5, NDCG@10, MRR, MAP@10, and Precision@5."""
    eval_df = pd.DataFrame(
        {
            "query_id": np.asarray(query_ids),
            "y_true": np.asarray(y_true, dtype=float),
            "y_score": np.asarray(y_score, dtype=float),
        }
    )

    records: list[dict[str, float | str]] = []
    for qid, grp in eval_df.groupby("query_id", sort=False):
        # Deterministic tie-breaking via mergesort on descending y_score
        order = np.argsort(-grp["y_score"].to_numpy(), kind="mergesort")
        sorted_rel = grp["y_true"].to_numpy()[order]
        records.append(
            {
                "query_id": str(qid),
                "ndcg@5": ndcg_at_k(sorted_rel, 5),
                "ndcg@10": ndcg_at_k(sorted_rel, 10),
                "mrr": reciprocal_rank(sorted_rel, relevant_threshold=relevant_threshold),
                "map@10": average_precision_at_k(sorted_rel, 10, relevant_threshold=relevant_threshold),
                "precision@5": precision_at_k(sorted_rel, 5, relevant_threshold=relevant_threshold),
            }
        )
    return pd.DataFrame(records)


def summarize_with_bootstrap_ci(
    per_query_df: pd.DataFrame,
    n_bootstrap: int = 400,
    seed: int = 42,
) -> dict[str, tuple[float, float, float]]:
    """Return {metric: (mean, ci_low_95, ci_high_95)} via query-level bootstrap."""
    rng = np.random.default_rng(seed)
    metric_cols = [c for c in per_query_df.columns if c != "query_id"]
    n_q = len(per_query_df)
    summary: dict[str, tuple[float, float, float]] = {}

    for col in metric_cols:
        vals = per_query_df[col].to_numpy(dtype=float)
        mean_val = float(np.mean(vals))
        if n_q <= 1:
            summary[col] = (mean_val, mean_val, mean_val)
            continue
        boot_means = np.empty(n_bootstrap, dtype=float)
        for b in range(n_bootstrap):
            idx = rng.integers(0, n_q, size=n_q)
            boot_means[b] = np.mean(vals[idx])
        lo, hi = np.percentile(boot_means, [2.5, 97.5])
        summary[col] = (mean_val, float(lo), float(hi))

    return summary


def compare_models_table(
    model_scores: dict[str, np.ndarray],
    query_ids: np.ndarray | pd.Series,
    y_true: np.ndarray | pd.Series,
    n_bootstrap: int = 400,
    seed: int = 42,
) -> pd.DataFrame:
    """Evaluate and tabulate multiple rankers with mean and 95% bootstrap CIs."""
    rows: list[dict[str, object]] = []
    for model_name, preds in model_scores.items():
        pq_df = evaluate_ranking_per_query(query_ids, y_true, preds)
        ci_stats = summarize_with_bootstrap_ci(pq_df, n_bootstrap=n_bootstrap, seed=seed)
        row: dict[str, object] = {"model": model_name}
        for metric, (m_val, lo, hi) in ci_stats.items():
            row[metric] = round(m_val, 4)
            row[f"{metric}_ci95"] = f"[{lo:.4f}, {hi:.4f}]"
        rows.append(row)
    return pd.DataFrame(rows).sort_values("ndcg@5", ascending=False).reset_index(drop=True)


def evaluate_by_slices(
    test_df: pd.DataFrame,
    y_score: np.ndarray,
    y_true_col: str = "relevance_grade",
) -> pd.DataFrame:
    """Slice-based error analysis across urgency, geo density, and cold-start presence."""
    df = test_df.copy()
    df["_pred"] = y_score

    # Query-level slices
    q_meta = (
        df.groupby("query_id", sort=False)
        .agg(
            is_urgent=("is_urgent", "first"),
            geo_density_slice=("geo_density_slice", "first"),
            has_relevant_cold_start=(
                "is_cold_start",
                lambda s: int(np.any((s.to_numpy() == 1) & (df.loc[s.index, y_true_col].to_numpy() >= 2))),
            ),
        )
        .reset_index()
    )
    pq_df = evaluate_ranking_per_query(df["query_id"], df[y_true_col], df["_pred"])
    merged = pq_df.merge(q_meta, on="query_id", how="left")

    slices: list[tuple[str, pd.Series]] = [
        ("Urgency: Urgent", merged["is_urgent"] == 1),
        ("Urgency: Scheduled", merged["is_urgent"] == 0),
        ("Geography: Dense", merged["geo_density_slice"] == "dense"),
        ("Geography: Sparse", merged["geo_density_slice"] == "sparse"),
        ("Cold-Start Relevant Present", merged["has_relevant_cold_start"] == 1),
        ("Established Providers Only", merged["has_relevant_cold_start"] == 0),
    ]

    rows: list[dict[str, object]] = []
    for label, mask in slices:
        sub = merged[mask]
        if len(sub) == 0:
            continue
        rows.append(
            {
                "slice": label,
                "n_queries": int(len(sub)),
                "ndcg@5": round(float(sub["ndcg@5"].mean()), 4),
                "ndcg@10": round(float(sub["ndcg@10"].mean()), 4),
                "mrr": round(float(sub["mrr"].mean()), 4),
                "map@10": round(float(sub["map@10"].mean()), 4),
            }
        )
    return pd.DataFrame(rows)


def compute_ranking_permutation_importance(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    X_val: np.ndarray,
    y_val: np.ndarray,
    query_ids_val: np.ndarray,
    feature_names: list[str],
    n_repeats: int = 4,
    seed: int = 42,
) -> pd.DataFrame:
    """Measure feature importance directly as drop in validation NDCG@5 when permuted."""
    rng = np.random.default_rng(seed)
    base_preds = predict_fn(X_val)
    base_ndcg = float(evaluate_ranking_per_query(query_ids_val, y_val, base_preds)["ndcg@5"].mean())

    X_work = X_val.copy()
    records: list[dict[str, float | str]] = []
    for col_idx, feat_name in enumerate(feature_names):
        orig_col = X_work[:, col_idx].copy()
        drops = np.empty(n_repeats, dtype=float)
        for rep in range(n_repeats):
            X_work[:, col_idx] = rng.permutation(orig_col)
            perm_preds = predict_fn(X_work)
            perm_ndcg = float(evaluate_ranking_per_query(query_ids_val, y_val, perm_preds)["ndcg@5"].mean())
            drops[rep] = base_ndcg - perm_ndcg
        X_work[:, col_idx] = orig_col
        records.append(
            {
                "feature": feat_name,
                "ndcg5_drop_mean": float(np.mean(drops)),
                "ndcg5_drop_std": float(np.std(drops)),
            }
        )

    return pd.DataFrame(records).sort_values("ndcg5_drop_mean", ascending=False).reset_index(drop=True)
