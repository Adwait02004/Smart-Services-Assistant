"""End-to-end training, evaluation, artifact persistence, and two-stage inference CLI."""

from __future__ import annotations

import argparse
import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.config import ARTIFACTS_DIR, DATA_DIR, PipelineConfig
from src.data.generate_dataset import load_or_generate_dataset
from src.evaluation.metrics import (
    compare_models_table,
    compute_ranking_permutation_importance,
    evaluate_by_slices,
)
from src.features.engineering import RankingFeaturePipeline
from src.models.rankers import (
    GradientBoostedRanker,
    HeuristicWeightedRanker,
    PairwiseLogisticRanker,
    PointwiseRidgeRanker,
)
from src.models.reranker import (
    compute_ucb_exploration_bonus,
    format_provider_explanation,
    mmr_rerank,
)
from src.nlp.semantic_retrieval import SemanticRetriever
from src.nlp.sentiment import (
    SentimentBenchmarkReport,
    SupervisedReviewSentimentModel,
    aggregate_provider_sentiment,
    score_reviews_vader_and_absa,
)


@dataclass
class RecommenderBundle:
    """Serializable inference and evaluation bundle."""

    config: PipelineConfig
    providers_df: pd.DataFrame
    provider_sentiment_df: pd.DataFrame
    sentiment_model: SupervisedReviewSentimentModel
    retriever: SemanticRetriever
    feature_pipeline: RankingFeaturePipeline
    best_ranker: Any
    linear_explainer: PointwiseRidgeRanker
    best_model_name: str
    sentiment_benchmark: SentimentBenchmarkReport


def train_and_evaluate(
    config: PipelineConfig | None = None,
    data_dir: Path = DATA_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
    save_artifacts: bool = True,
) -> tuple[RecommenderBundle, dict[str, pd.DataFrame]]:
    """Run full ML pipeline: data load -> NLP -> zero-leakage splits -> LTR -> eval."""
    cfg = config or PipelineConfig()
    ds = load_or_generate_dataset(data_dir=data_dir, config=cfg)

    # 1. NLP: VADER + ABSA + Supervised Sentiment (split strictly by provider_id)
    scored_reviews = score_reviews_vader_and_absa(ds.reviews)
    rev_splitter = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=cfg.seed)
    rev_train_idx, rev_test_idx = next(
        rev_splitter.split(scored_reviews, groups=scored_reviews["provider_id"])
    )
    rev_train = scored_reviews.iloc[rev_train_idx]
    rev_test = scored_reviews.iloc[rev_test_idx]

    sup_sentiment = SupervisedReviewSentimentModel(random_state=cfg.seed)
    sup_sentiment.fit(rev_train["review_text"], rev_train["sentiment_label"])
    sentiment_report = sup_sentiment.evaluate_against_vader(rev_test)

    scored_reviews["supervised_polarity"] = sup_sentiment.predict_polarity_score(
        scored_reviews["review_text"]
    )
    provider_sentiment_df = aggregate_provider_sentiment(
        scored_reviews,
        all_provider_ids=ds.providers["provider_id"],
        halflife_days=cfg.review_halflife_days,
    )

    # 2. Stage 1 Semantic Retriever (TF-IDF + TruncatedSVD LSA)
    retriever = SemanticRetriever(n_components=cfg.lsa_components, random_state=cfg.seed)
    retriever.fit(ds.providers, reviews_df=ds.reviews)

    # 3. Query-Grouped Train (70%) / Validation (15%) / Test (15%) Split
    interactions = ds.interactions.copy()
    gss_outer = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=cfg.seed)
    train_idx, temp_idx = next(
        gss_outer.split(interactions, interactions["relevance_grade"], groups=interactions["query_id"])
    )
    train_inter = interactions.iloc[train_idx].reset_index(drop=True)
    temp_inter = interactions.iloc[temp_idx].reset_index(drop=True)

    gss_inner = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=cfg.seed + 1)
    val_idx, test_idx = next(
        gss_inner.split(temp_inter, temp_inter["relevance_grade"], groups=temp_inter["query_id"])
    )
    val_inter = temp_inter.iloc[val_idx].reset_index(drop=True)
    test_inter = temp_inter.iloc[test_idx].reset_index(drop=True)

    # 4. Zero-Leakage Feature Engineering (fit statistics and scalers ONLY on train)
    feat_pipe = RankingFeaturePipeline(
        bayesian_prior_weight=cfg.bayesian_prior_weight,
        distance_decay_km=cfg.distance_decay_km,
    )
    train_feat_df = feat_pipe.build_raw_features(
        train_inter, ds.providers, provider_sentiment_df, retriever, fit_stats=True
    )
    val_feat_df = feat_pipe.build_raw_features(
        val_inter, ds.providers, provider_sentiment_df, retriever, fit_stats=False
    )
    test_feat_df = feat_pipe.build_raw_features(
        test_inter, ds.providers, provider_sentiment_df, retriever, fit_stats=False
    )

    X_train = feat_pipe.fit_transform(train_feat_df)
    X_val = feat_pipe.transform(val_feat_df)
    X_test = feat_pipe.transform(test_feat_df)

    y_train = train_feat_df["relevance_grade"].to_numpy(dtype=float)
    y_val = val_feat_df["relevance_grade"].to_numpy(dtype=float)
    y_test = test_feat_df["relevance_grade"].to_numpy(dtype=float)

    q_train = train_feat_df["query_id"].to_numpy()
    q_val = val_feat_df["query_id"].to_numpy()
    q_test = test_feat_df["query_id"].to_numpy()

    # 5. Train & Compare Ranking Models
    heuristic_ranker = HeuristicWeightedRanker()
    ridge_ranker = PointwiseRidgeRanker(alpha=12.0).fit(X_train, y_train, q_train)
    pairwise_ranker = PairwiseLogisticRanker(C=1.0, random_state=cfg.seed).fit(
        X_train, y_train, q_train
    )
    gbdt_ranker = GradientBoostedRanker(random_state=cfg.seed).fit(
        X_train, y_train, q_train, X_val=X_val, y_val=y_val, query_ids_val=q_val
    )

    val_scores = {
        heuristic_ranker.name: heuristic_ranker.predict_from_df(val_feat_df),
        ridge_ranker.name: ridge_ranker.predict(X_val),
        pairwise_ranker.name: pairwise_ranker.predict(X_val),
        gbdt_ranker.name: gbdt_ranker.predict(X_val),
    }
    val_comparison = compare_models_table(
        val_scores, q_val, y_val, n_bootstrap=cfg.bootstrap_samples, seed=cfg.seed
    )

    test_scores = {
        heuristic_ranker.name: heuristic_ranker.predict_from_df(test_feat_df),
        ridge_ranker.name: ridge_ranker.predict(X_test),
        pairwise_ranker.name: pairwise_ranker.predict(X_test),
        gbdt_ranker.name: gbdt_ranker.predict(X_test),
    }
    test_comparison = compare_models_table(
        test_scores, q_test, y_test, n_bootstrap=cfg.bootstrap_samples, seed=cfg.seed
    )

    model_registry: dict[str, Any] = {
        heuristic_ranker.name: heuristic_ranker,
        ridge_ranker.name: ridge_ranker,
        pairwise_ranker.name: pairwise_ranker,
        gbdt_ranker.name: gbdt_ranker,
    }
    best_model_name = str(val_comparison.iloc[0]["model"])
    best_ranker = model_registry[best_model_name]

    # Slice analysis and permutation importance on best learned model
    best_test_preds = test_scores[best_model_name]
    slice_df = evaluate_by_slices(test_feat_df, best_test_preds)

    feature_names = feat_pipe.get_feature_names()
    if best_model_name == heuristic_ranker.name:
        imp_df = compute_ranking_permutation_importance(
            gbdt_ranker.predict, X_val, y_val, q_val, feature_names, n_repeats=3, seed=cfg.seed
        )
    else:
        imp_df = compute_ranking_permutation_importance(
            best_ranker.predict, X_val, y_val, q_val, feature_names, n_repeats=3, seed=cfg.seed
        )

    bundle = RecommenderBundle(
        config=cfg,
        providers_df=ds.providers,
        provider_sentiment_df=provider_sentiment_df,
        sentiment_model=sup_sentiment,
        retriever=retriever,
        feature_pipeline=feat_pipe,
        best_ranker=best_ranker,
        linear_explainer=ridge_ranker,
        best_model_name=best_model_name,
        sentiment_benchmark=sentiment_report,
    )

    tables = {
        "val_comparison": val_comparison,
        "test_comparison": test_comparison,
        "slice_analysis": slice_df,
        "feature_importance": imp_df,
    }

    if save_artifacts:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        with open(artifacts_dir / "recommender_bundle.pkl", "wb") as f:
            pickle.dump(bundle, f)
        val_comparison.to_csv(artifacts_dir / "val_model_comparison.csv", index=False)
        test_comparison.to_csv(artifacts_dir / "test_model_comparison.csv", index=False)
        slice_df.to_csv(artifacts_dir / "slice_analysis.csv", index=False)
        imp_df.to_csv(artifacts_dir / "feature_importance.csv", index=False)
        summary_payload = {
            "best_model": best_model_name,
            "sentiment_benchmark": {
                "vader_accuracy": round(sentiment_report.vader_accuracy, 4),
                "vader_macro_f1": round(sentiment_report.vader_macro_f1, 4),
                "supervised_accuracy": round(sentiment_report.supervised_accuracy, 4),
                "supervised_macro_f1": round(sentiment_report.supervised_macro_f1, 4),
            },
            "n_train_rows": int(len(train_feat_df)),
            "n_val_rows": int(len(val_feat_df)),
            "n_test_rows": int(len(test_feat_df)),
        }
        with open(artifacts_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=2)

    return bundle, tables


def load_bundle(artifacts_dir: Path = ARTIFACTS_DIR) -> RecommenderBundle:
    """Load persisted RecommenderBundle from disk."""
    bundle_path = artifacts_dir / "recommender_bundle.pkl"
    if not bundle_path.exists():
        raise FileNotFoundError(
            f"No trained bundle found at {bundle_path}. Run `python -m src.pipeline train` first."
        )
    with open(bundle_path, "rb") as f:
        return pickle.load(f)


def recommend_for_query(
    bundle: RecommenderBundle,
    query_text: str,
    user_lat: float,
    user_lon: float,
    requested_slot: str = "morning",
    is_urgent: bool = False,
    max_budget: float = 120.0,
    top_k: int = 5,
    use_mmr: bool = True,
    use_ucb: bool = True,
) -> pd.DataFrame:
    """Execute full 3-stage recommendation: Retrieve -> LTR Score -> UCB + MMR + Explain."""
    candidates = bundle.retriever.retrieve_candidates(
        query_text=query_text,
        user_lat=user_lat,
        user_lon=user_lon,
        top_k=bundle.config.retrieval_top_k,
    )

    synth_inter = pd.DataFrame(
        {
            "query_id": "LIVE_QUERY",
            "user_id": "LIVE_USER",
            "query_text": query_text,
            "user_lat": float(user_lat),
            "user_lon": float(user_lon),
            "requested_slot": requested_slot,
            "is_urgent": int(is_urgent),
            "max_budget": float(max_budget),
            "provider_id": candidates["provider_id"],
        }
    )

    feat_df = bundle.feature_pipeline.build_raw_features(
        synth_inter,
        bundle.providers_df,
        bundle.provider_sentiment_df,
        bundle.retriever,
        fit_stats=False,
    )
    X_cand = bundle.feature_pipeline.transform(feat_df)

    if isinstance(bundle.best_ranker, HeuristicWeightedRanker):
        ltr_scores = bundle.best_ranker.predict_from_df(feat_df)
    else:
        ltr_scores = bundle.best_ranker.predict(X_cand)

    final_scores = ltr_scores.copy()
    if use_ucb:
        ucb_bonus = compute_ucb_exploration_bonus(
            feat_df["review_count"].to_numpy(),
            alpha=bundle.config.ucb_exploration_alpha,
        )
        final_scores = final_scores + ucb_bonus

    if use_mmr:
        emb = np.vstack(
            [
                bundle.retriever.get_embedding_for_provider(pid)
                for pid in feat_df["provider_id"].astype(str)
            ]
        )
        selected_idx = mmr_rerank(
            final_scores,
            emb,
            top_k=top_k,
            lambda_mult=bundle.config.mmr_lambda,
        )
    else:
        selected_idx = np.argsort(-final_scores)[:top_k].tolist()

    feature_names = bundle.feature_pipeline.get_feature_names()
    rows: list[dict[str, Any]] = []
    for rank, idx in enumerate(selected_idx, start=1):
        row = feat_df.iloc[idx]
        drivers = bundle.linear_explainer.explain_instance(X_cand[idx], feature_names, top_k=3)
        rows.append(
            {
                "rank": rank,
                "provider_id": row["provider_id"],
                "business_name": row["business_name"],
                "category": row["category"],
                "score": round(float(final_scores[idx]), 4),
                "distance_km": round(float(row["distance_km"]), 2),
                "hourly_rate": float(row["hourly_rate"]),
                "bayesian_rating": round(float(row["bayesian_rating"]), 2),
                "review_count": int(row["review_count"]),
                "semantic_blend": round(float(row["semantic_blend"]), 3),
                "explanation": format_provider_explanation(row, top_drivers=drivers),
            }
        )
    return pd.DataFrame(rows)


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Smart Local Services Two-Stage Recommendation & LTR Pipeline"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("train", help="Generate/load data, train models, evaluate, and save bundle.")

    rec_p = sub.add_parser("recommend", help="Run live 3-stage recommendation for a query.")
    rec_p.add_argument("--query", type=str, required=True, help="Free-text service request.")
    rec_p.add_argument("--lat", type=float, default=37.7749, help="User latitude.")
    rec_p.add_argument("--lon", type=float, default=-122.4194, help="User longitude.")
    rec_p.add_argument("--slot", type=str, default="morning", help="Requested time slot.")
    rec_p.add_argument("--urgent", action="store_true", help="Flag urgent/emergency request.")
    rec_p.add_argument("--budget", type=float, default=120.0, help="Max hourly budget.")
    rec_p.add_argument("--top-k", type=int, default=5, help="Number of results to return.")

    args = parser.parse_args()
    if args.command == "train":
        bundle, tables = train_and_evaluate()
        print("=== Sentiment Benchmark (Held-Out Providers) ===")
        print(bundle.sentiment_benchmark)
        print("\n=== Test Set Ranking Comparison (95% Bootstrap CIs) ===")
        print(tables["test_comparison"].to_string(index=False))
        print(f"\nSelected Best Model: {bundle.best_model_name}")
        print("\n=== Test Set Slice Analysis ===")
        print(tables["slice_analysis"].to_string(index=False))
        print("\n=== Top 10 Validation Permutation Feature Importances (NDCG@5 Drop) ===")
        print(tables["feature_importance"].head(10).to_string(index=False))
    elif args.command == "recommend":
        bundle = load_bundle()
        recs = recommend_for_query(
            bundle=bundle,
            query_text=args.query,
            user_lat=args.lat,
            user_lon=args.lon,
            requested_slot="emergency_24_7" if args.urgent else args.slot,
            is_urgent=args.urgent,
            max_budget=args.budget,
            top_k=args.top_k,
        )
        print(recs.to_string(index=False))


if __name__ == "__main__":
    _main()
