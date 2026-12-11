"""Python-only Streamlit ML Evaluation & Recommendation Explorer.

Provides an interactive Data Science / ML workbench over the three-stage
recommendation pipeline (Stage 1 Semantic + Geo Retrieval, Stage 2 LTR Scoring,
Stage 3 UCB Cold-Start + MMR Diversity) without any web/MERN stack boilerplate.
"""

from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.config import ARTIFACTS_DIR, DATA_DIR, PipelineConfig, TIME_SLOTS
from src.data.generate_dataset import NEIGHBORHOODS, load_or_generate_dataset
from src.models.rankers import HeuristicWeightedRanker
from src.models.reranker import compute_ucb_exploration_bonus, mmr_rerank
from src.nlp.sentiment import score_reviews_vader_and_absa
from src.pipeline import RecommenderBundle, load_bundle, train_and_evaluate


st.set_page_config(
    page_title="Smart Services ML & LTR Workbench",
    page_icon=":material/analytics:",
    layout="wide",
)


@st.cache_resource
def get_recommender_bundle() -> RecommenderBundle:
    """Load persisted ML bundle or train cleanly if artifacts are absent."""
    bundle_path = ARTIFACTS_DIR / "recommender_bundle.pkl"
    if bundle_path.exists():
        return load_bundle(ARTIFACTS_DIR)
    bundle, _ = train_and_evaluate(
        config=PipelineConfig(),
        data_dir=DATA_DIR,
        artifacts_dir=ARTIFACTS_DIR,
        save_artifacts=True,
    )
    return bundle


@st.cache_data(ttl="1h")
def load_evaluation_artifacts() -> dict[str, object]:
    """Load precomputed evaluation CSV/JSON artifacts."""
    return {
        "test_comp": pd.read_csv(ARTIFACTS_DIR / "test_model_comparison.csv"),
        "val_comp": pd.read_csv(ARTIFACTS_DIR / "val_model_comparison.csv"),
        "slices": pd.read_csv(ARTIFACTS_DIR / "slice_analysis.csv"),
        "importance": pd.read_csv(ARTIFACTS_DIR / "feature_importance.csv"),
        "summary": json.loads((ARTIFACTS_DIR / "metrics_summary.json").read_text(encoding="utf-8")),
    }


@st.cache_data(ttl="1h")
def load_catalog_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load provider and review tables for EDA inspection."""
    ds = load_or_generate_dataset(data_dir=DATA_DIR, config=PipelineConfig())
    return ds.providers, ds.reviews


def run_detailed_inference(
    bundle: RecommenderBundle,
    query_text: str,
    user_lat: float,
    user_lon: float,
    requested_slot: str,
    is_urgent: bool,
    max_budget: float,
    top_k: int,
    use_mmr: bool,
    mmr_lambda: float,
    use_ucb: bool,
    ucb_alpha: float,
) -> tuple[pd.DataFrame, dict[str, list[tuple[str, float]]]]:
    """Run all 3 stages and return ranked results plus per-provider driver breakdowns."""
    candidates = bundle.retriever.retrieve_candidates(
        query_text=query_text,
        user_lat=user_lat,
        user_lon=user_lon,
        top_k=bundle.config.retrieval_top_k,
    )

    synth_inter = pd.DataFrame(
        {
            "query_id": "STREAMLIT_QUERY",
            "user_id": "STREAMLIT_USER",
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

    ucb_bonus = (
        compute_ucb_exploration_bonus(feat_df["review_count"].to_numpy(), alpha=ucb_alpha)
        if use_ucb
        else np.zeros(len(feat_df), dtype=float)
    )
    final_scores = ltr_scores + ucb_bonus

    if use_mmr:
        emb = np.vstack(
            [
                bundle.retriever.get_embedding_for_provider(pid)
                for pid in feat_df["provider_id"].astype(str)
            ]
        )
        selected_idx = mmr_rerank(final_scores, emb, top_k=top_k, lambda_mult=mmr_lambda)
    else:
        selected_idx = np.argsort(-final_scores)[:top_k].tolist()

    stage1_ranks = np.argsort(np.argsort(-candidates["stage1_score"].to_numpy())) + 1
    feature_names = bundle.feature_pipeline.get_feature_names()

    rows: list[dict[str, object]] = []
    drivers_by_pid: dict[str, list[tuple[str, float]]] = {}
    for final_rank, idx in enumerate(selected_idx, start=1):
        row = feat_df.iloc[idx]
        pid = str(row["provider_id"])
        drivers_by_pid[pid] = bundle.linear_explainer.explain_instance(
            X_cand[idx], feature_names, top_k=8
        )
        rows.append(
            {
                "rank": final_rank,
                "stage1_rank": int(stage1_ranks[idx]),
                "provider_id": pid,
                "business_name": row["business_name"],
                "category": row["category"],
                "final_score": round(float(final_scores[idx]), 4),
                "ltr_score": round(float(ltr_scores[idx]), 4),
                "ucb_bonus": round(float(ucb_bonus[idx]), 4),
                "semantic_match": round(float(row["semantic_blend"]), 3),
                "distance_km": round(float(row["distance_km"]), 2),
                "hourly_rate": float(row["hourly_rate"]),
                "bayesian_rating": round(float(row["bayesian_rating"]), 2),
                "review_count": int(row["review_count"]),
                "slot_match": bool(row["slot_match"] > 0.5),
            }
        )

    return pd.DataFrame(rows), drivers_by_pid


# Load cached ML bundle and evaluation summaries
bundle = get_recommender_bundle()
artifacts = load_evaluation_artifacts()
test_comp: pd.DataFrame = artifacts["test_comp"]  # type: ignore[assignment]
slices_df: pd.DataFrame = artifacts["slices"]  # type: ignore[assignment]
imp_df: pd.DataFrame = artifacts["importance"]  # type: ignore[assignment]
summary: dict = artifacts["summary"]  # type: ignore[assignment]

st.title("Smart services recommendation & LTR workbench")
st.caption(
    "Pure Python Data Science & ML workbench: TF-IDF/LSA retrieval, aspect + supervised NLP sentiment, "
    "HistGradientBoosting & pairwise Learning-to-Rank, and UCB/MMR re-ranking."
)

# KPI summary row
best_row = test_comp.iloc[0]
heur_row = test_comp[test_comp["model"] == "HeuristicWeightedBaseline"].iloc[0]
sent_bench = summary["sentiment_benchmark"]

ndcg5_delta = float(best_row["ndcg@5"]) - float(heur_row["ndcg@5"])
map10_delta = float(best_row["map@10"]) - float(heur_row["map@10"])
f1_delta = float(sent_bench["supervised_macro_f1"]) - float(sent_bench["vader_macro_f1"])

with st.container(horizontal=True):
    st.metric(
        "Selected ranker",
        str(summary["best_model"]),
        f"{summary['n_test_rows']:,} test pairs",
        border=True,
    )
    st.metric(
        "Test NDCG@5",
        f"{best_row['ndcg@5']:.4f}",
        f"+{ndcg5_delta:.4f} vs heuristic",
        border=True,
    )
    st.metric(
        "Test MAP@10",
        f"{best_row['map@10']:.4f}",
        f"+{map10_delta:.4f} vs heuristic",
        border=True,
    )
    st.metric(
        "Supervised sentiment macro-F1",
        f"{sent_bench['supervised_macro_f1']:.4f}",
        f"+{f1_delta:.4f} vs VADER",
        border=True,
    )

# Sidebar controls for post-processing hyperparameters
with st.sidebar:
    st.header("Inference & re-ranking controls")
    top_k = st.slider("Top-K results", min_value=3, max_value=12, value=5)
    use_mmr = st.toggle("Enable MMR diversity re-ranking", value=True)
    mmr_lambda = st.slider(
        "MMR relevance vs diversity (λ)",
        min_value=0.30,
        max_value=1.00,
        value=float(bundle.config.mmr_lambda),
        step=0.02,
        disabled=not use_mmr,
    )
    use_ucb = st.toggle("Enable UCB cold-start bonus", value=True)
    ucb_alpha = st.slider(
        "UCB exploration weight (α)",
        min_value=0.0,
        max_value=0.40,
        value=float(bundle.config.ucb_exploration_alpha),
        step=0.02,
        disabled=not use_ucb,
    )
    st.caption(
        f"Train rows: {summary['n_train_rows']:,} | Val: {summary['n_val_rows']:,} | Test: {summary['n_test_rows']:,}"
    )


tab_infer, tab_eval, tab_nlp = st.tabs(
    [
        ":material/search: Live 3-stage ranker",
        ":material/bar_chart: Model & slice benchmarks",
        ":material/psychology: NLP & dataset diagnostics",
    ],
    on_change="rerun",
)

if tab_infer.open:
    with tab_infer:
        preset_queries = {
            "Plumbing leak (urgent)": "leaking pipe under kitchen sink need urgent plumber tonight",
            "AC warm air (HVAC)": "air conditioner blowing warm air loud humming noise",
            "Brake squeak (Auto)": "car brakes squeaking loudly need mobile mechanic",
            "Deep cleaning": "move out deep cleaning for two bedroom apartment",
            "Breaker tripping": "circuit breaker keeps tripping in living room electrician",
        }
        selected_preset = st.pills(
            "Sample queries",
            options=list(preset_queries.keys()),
            default="Plumbing leak (urgent)",
        )
        default_q = preset_queries.get(selected_preset or "Plumbing leak (urgent)")

        with st.form("query_inference_form"):
            col_q, col_hood = st.columns([2, 1])
            with col_q:
                query_text = st.text_input("Service request query", value=default_q)
            with col_hood:
                hood_names = [h["name"] for h in NEIGHBORHOODS]
                chosen_hood = st.selectbox("Neighborhood", options=hood_names, index=0)

            col_s, col_b, col_u = st.columns([1, 1, 1], vertical_alignment="bottom")
            with col_s:
                requested_slot = st.selectbox("Requested time slot", options=list(TIME_SLOTS), index=4)
            with col_b:
                max_budget = st.number_input("Max hourly budget ($)", min_value=30.0, max_value=300.0, value=130.0, step=10.0)
            with col_u:
                is_urgent = st.toggle("Urgent / emergency dispatch", value=True)

            submitted = st.form_submit_button("Run 3-stage ranking", type="primary", icon=":material/play_arrow:")

        hood_meta = next(h for h in NEIGHBORHOODS if h["name"] == chosen_hood)
        effective_slot = "emergency_24_7" if is_urgent else requested_slot

        recs_df, drivers_by_pid = run_detailed_inference(
            bundle=bundle,
            query_text=query_text,
            user_lat=float(hood_meta["lat"]),
            user_lon=float(hood_meta["lon"]),
            requested_slot=effective_slot,
            is_urgent=is_urgent,
            max_budget=float(max_budget),
            top_k=top_k,
            use_mmr=use_mmr,
            mmr_lambda=mmr_lambda,
            use_ucb=use_ucb,
            ucb_alpha=ucb_alpha,
        )

        with st.container(border=True):
            st.subheader("Ranked recommendations (Stage 1 retrieval -> LTR -> UCB + MMR)")
            st.dataframe(
                recs_df,
                column_config={
                    "rank": st.column_config.NumberColumn("Rank", format="%d"),
                    "stage1_rank": st.column_config.NumberColumn("Stage 1 rank", format="%d"),
                    "provider_id": st.column_config.TextColumn("ID"),
                    "business_name": st.column_config.TextColumn("Provider", pinned=True),
                    "category": st.column_config.TextColumn("Category"),
                    "final_score": st.column_config.NumberColumn("Final score", format="%.4f"),
                    "ltr_score": st.column_config.NumberColumn("LTR score", format="%.4f"),
                    "ucb_bonus": st.column_config.NumberColumn("UCB bonus", format="%.4f"),
                    "semantic_match": st.column_config.ProgressColumn(
                        "Semantic match", min_value=0.0, max_value=1.0, format="%.3f"
                    ),
                    "distance_km": st.column_config.NumberColumn("Distance (km)", format="%.2f"),
                    "hourly_rate": st.column_config.NumberColumn("Rate", format="$%.2f"),
                    "bayesian_rating": st.column_config.NumberColumn("Bayes rating", format="%.2f"),
                    "review_count": st.column_config.NumberColumn("Reviews", format="%d"),
                    "slot_match": st.column_config.CheckboxColumn("Slot match"),
                },
                hide_index=True,
            )

        with st.container(border=True):
            st.subheader("Per-provider feature attribution breakdown")
            provider_options = {
                f"#{r['rank']} {r['business_name']} ({r['provider_id']})": r["provider_id"]
                for _, r in recs_df.iterrows()
            }
            chosen_label = st.selectbox("Inspect ranking drivers for provider", options=list(provider_options.keys()))
            chosen_pid = provider_options[chosen_label]
            driver_df = pd.DataFrame(
                drivers_by_pid[chosen_pid], columns=["feature", "contribution"]
            )
            driver_df["direction"] = np.where(driver_df["contribution"] >= 0, "Positive", "Negative")

            attr_chart = (
                alt.Chart(driver_df)
                .mark_bar()
                .encode(
                    x=alt.X("contribution:Q", title="Linear feature contribution (coef × standardized value)"),
                    y=alt.Y("feature:N", sort="-x", title="Feature"),
                    color=alt.Color(
                        "direction:N",
                        scale=alt.Scale(domain=["Positive", "Negative"], range=["#2e7d32", "#c62828"]),
                        legend=None,
                    ),
                    tooltip=["feature:N", alt.Tooltip("contribution:Q", format="+.4f")],
                )
                .properties(height=280)
            )
            st.altair_chart(attr_chart)

if tab_eval.open:
    with tab_eval:
        col_left, col_right = st.columns(2)
        with col_left:
            with st.container(border=True, height="stretch"):
                st.subheader("Held-out test ranking comparison")
                st.dataframe(
                    test_comp[["model", "ndcg@5", "ndcg@5_ci95", "ndcg@10", "mrr", "map@10", "precision@5"]],
                    hide_index=True,
                )
                melt_df = test_comp.melt(
                    id_vars="model",
                    value_vars=["ndcg@5", "ndcg@10", "mrr", "map@10", "precision@5"],
                    var_name="metric",
                    value_name="score",
                )
                comp_chart = (
                    alt.Chart(melt_df)
                    .mark_bar()
                    .encode(
                        x=alt.X("metric:N", title="Ranking metric"),
                        y=alt.Y("score:Q", title="Score", scale=alt.Scale(domain=[0, 1.05])),
                        xOffset="model:N",
                        color=alt.Color("model:N", title="Model"),
                        tooltip=["model:N", "metric:N", alt.Tooltip("score:Q", format=".4f")],
                    )
                    .properties(height=300)
                )
                st.altair_chart(comp_chart)

        with col_right:
            with st.container(border=True, height="stretch"):
                st.subheader("Slice-based error analysis (best model)")
                st.dataframe(slices_df, hide_index=True)
                slice_chart = (
                    alt.Chart(slices_df)
                    .mark_bar(color="#1f77b4")
                    .encode(
                        x=alt.X("ndcg@5:Q", title="NDCG@5", scale=alt.Scale(domain=[0.5, 1.0])),
                        y=alt.Y("slice:N", sort="-x", title="Evaluation slice"),
                        tooltip=["slice:N", "n_queries:Q", "ndcg@5:Q", "ndcg@10:Q", "map@10:Q"],
                    )
                    .properties(height=280)
                )
                st.altair_chart(slice_chart)

        with st.container(border=True):
            st.subheader("Top 12 validation permutation feature importances (NDCG@5 drop)")
            top_imp = imp_df.head(12)
            imp_chart = (
                alt.Chart(top_imp)
                .mark_bar(color="#2b6cb0")
                .encode(
                    x=alt.X("ndcg5_drop_mean:Q", title="Mean NDCG@5 drop when permuted"),
                    y=alt.Y("feature:N", sort="-x", title="Feature"),
                    tooltip=[
                        "feature:N",
                        alt.Tooltip("ndcg5_drop_mean:Q", format=".4f"),
                        alt.Tooltip("ndcg5_drop_std:Q", format=".4f"),
                    ],
                )
                .properties(height=340)
            )
            st.altair_chart(imp_chart)

if tab_nlp.open:
    with tab_nlp:
        providers_df, reviews_df = load_catalog_tables()

        col_sent, col_live = st.columns(2)
        with col_sent:
            with st.container(border=True, height="stretch"):
                st.subheader("Held-out provider sentiment benchmark")
                sent_df = pd.DataFrame(
                    [
                        {
                            "model": "VADER lexicon baseline",
                            "accuracy": sent_bench["vader_accuracy"],
                            "macro_f1": sent_bench["vader_macro_f1"],
                        },
                        {
                            "model": "Supervised TF-IDF + LogisticRegression",
                            "accuracy": sent_bench["supervised_accuracy"],
                            "macro_f1": sent_bench["supervised_macro_f1"],
                        },
                    ]
                )
                st.dataframe(sent_df, hide_index=True)
                sent_melt = sent_df.melt(id_vars="model", var_name="metric", value_name="score")
                sent_chart = (
                    alt.Chart(sent_melt)
                    .mark_bar()
                    .encode(
                        x=alt.X("metric:N", title="Metric"),
                        y=alt.Y("score:Q", title="Score", scale=alt.Scale(domain=[0, 1.0])),
                        xOffset="model:N",
                        color=alt.Color("model:N", title="Sentiment model"),
                        tooltip=["model:N", "metric:N", alt.Tooltip("score:Q", format=".4f")],
                    )
                    .properties(height=240)
                )
                st.altair_chart(sent_chart)

        with col_live:
            with st.container(border=True, height="stretch"):
                st.subheader("Interactive review sentiment & ABSA inspector")
                with st.form("absa_inspector_form"):
                    sample_rev = st.text_area(
                        "Enter a service review to inspect VADER, supervised ML, and aspect scores",
                        value=(
                            "Technician arrived very late and kept us waiting. "
                            "However, the pipe repair quality was spotless and pricing was transparent."
                        ),
                        height=100,
                    )
                    run_absa = st.form_submit_button("Analyze review", icon=":material/psychology:")

                rev_input = pd.DataFrame([{"review_text": sample_rev}])
                scored_one = score_reviews_vader_and_absa(rev_input).iloc[0]
                sup_pol = float(bundle.sentiment_model.predict_polarity_score(pd.Series([sample_rev]))[0])

                with st.container(horizontal=True):
                    st.metric("VADER compound", f"{scored_one['vader_compound']:+.3f}", border=True)
                    st.metric("Supervised ML polarity", f"{sup_pol:+.3f}", border=True)

                aspect_rows = []
                for asp in ["punctuality", "quality", "pricing", "communication"]:
                    val = scored_one[f"absa_{asp}"]
                    aspect_rows.append(
                        {
                            "aspect": asp,
                            "score": None if pd.isna(val) else round(float(val), 3),
                            "status": "Not mentioned" if pd.isna(val) else ("Positive" if val >= 0 else "Negative"),
                        }
                    )
                st.dataframe(pd.DataFrame(aspect_rows), hide_index=True)

        with st.container(border=True):
            st.subheader("Provider catalog diagnostics (spatial clusters & cold-start variance)")
            c_geo, c_cold = st.columns(2)
            with c_geo:
                geo_chart = (
                    alt.Chart(providers_df)
                    .mark_circle(size=55, opacity=0.75)
                    .encode(
                        x=alt.X("longitude:Q", title="Longitude", scale=alt.Scale(zero=False)),
                        y=alt.Y("latitude:Q", title="Latitude", scale=alt.Scale(zero=False)),
                        color=alt.Color("geo_density:N", title="Geo density"),
                        tooltip=["business_name:N", "category:N", "neighborhood:N", "review_count:Q"],
                    )
                    .properties(height=280, title="Provider spatial distribution")
                )
                st.altair_chart(geo_chart)
            with c_cold:
                rated = providers_df.dropna(subset=["observed_avg_rating"]).copy()
                rated["cold_start_flag"] = np.where(rated["review_count"] <= 3, "Cold-start (<=3)", "Established")
                cold_chart = (
                    alt.Chart(rated)
                    .mark_circle(size=55, opacity=0.75)
                    .encode(
                        x=alt.X("review_count:Q", title="Review count"),
                        y=alt.Y("observed_avg_rating:Q", title="Raw average rating", scale=alt.Scale(domain=[1.5, 5.1])),
                        color=alt.Color("cold_start_flag:N", title="Segment"),
                        tooltip=["business_name:N", "review_count:Q", "observed_avg_rating:Q"],
                    )
                    .properties(height=280, title="Raw rating variance vs. review volume")
                )
                st.altair_chart(cold_chart)
