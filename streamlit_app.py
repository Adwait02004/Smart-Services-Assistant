"""Python-only Streamlit ML Evaluation & Recommendation Explorer.

Provides an interactive Data Science / ML workbench over the three-stage
recommendation pipeline (Stage 1 Semantic + Geo Retrieval, Stage 2 LTR Scoring,
Stage 3 UCB Cold-Start + MMR Diversity) styled with a crisp light theme.
"""

from __future__ import annotations

import json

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
    initial_sidebar_state="expanded",
)


def style_light_chart(chart: alt.Chart) -> alt.Chart:
    """Apply consistent crisp light-mode styling to every Altair chart."""
    return (
        chart.configure(background="#FFFFFF", padding={"top": 8, "left": 6, "right": 8, "bottom": 6})
        .configure_view(stroke=None)
        .configure_axis(
            gridColor="#E2E8F0",
            domainColor="#CBD5E1",
            tickColor="#CBD5E1",
            labelColor="#334155",
            titleColor="#0F172A",
            labelFontSize=11,
            titleFontSize=12,
            titlePadding=8,
        )
        .configure_legend(
            labelColor="#334155",
            titleColor="#0F172A",
            labelFontSize=11,
            titleFontSize=12,
            orient="top",
        )
        .configure_title(color="#0F172A", fontSize=14, anchor="start")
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

# Top header & status pills
with st.container(gap="small"):
    st.title("Smart services recommendation & LTR workbench")
    st.caption(
        "Three-stage Python ML pipeline: TF-IDF + LSA candidate retrieval, multi-aspect & supervised NLP sentiment, "
        "HistGradientBoosting Learning-to-Rank, and UCB/MMR post-processing."
    )
    with st.container(horizontal=True, gap="small"):
        st.badge("Python ML & NLP", icon=":material/memory:", color="blue")
        st.badge("GroupShuffleSplit Zero-Leakage", icon=":material/verified:", color="violet")
        st.badge("3-Stage Retrieval + LTR + MMR", icon=":material/layers:", color="orange")

# KPI summary cards with uniform 4-column box sizing & progression sparklines
best_row = test_comp.iloc[0]
heur_row = test_comp[test_comp["model"] == "HeuristicWeightedBaseline"].iloc[0]
sent_bench = summary["sentiment_benchmark"]

ndcg5_delta = float(best_row["ndcg@5"]) - float(heur_row["ndcg@5"])
map10_delta = float(best_row["map@10"]) - float(heur_row["map@10"])
f1_delta = float(sent_bench["supervised_macro_f1"]) - float(sent_bench["vader_macro_f1"])

ndcg_progression = test_comp.sort_values("ndcg@5", ascending=True)["ndcg@5"].tolist()
map_progression = test_comp.sort_values("map@10", ascending=True)["map@10"].tolist()
f1_progression = [float(sent_bench["vader_macro_f1"]), float(sent_bench["supervised_macro_f1"])]

kpi_cols = st.columns(4, gap="medium")
with kpi_cols[0]:
    st.metric(
        "Selected ranker",
        str(summary["best_model"]),
        f"{summary['n_test_rows']:,} held-out pairs",
        border=True,
        height="stretch",
    )
with kpi_cols[1]:
    st.metric(
        "Test NDCG@5",
        f"{best_row['ndcg@5']:.4f}",
        f"+{ndcg5_delta:.4f} vs heuristic",
        border=True,
        height="stretch",
        chart_data=ndcg_progression,
        chart_type="bar",
    )
with kpi_cols[2]:
    st.metric(
        "Test MAP@10",
        f"{best_row['map@10']:.4f}",
        f"+{map10_delta:.4f} vs heuristic",
        border=True,
        height="stretch",
        chart_data=map_progression,
        chart_type="bar",
    )
with kpi_cols[3]:
    st.metric(
        "Supervised sentiment F1",
        f"{sent_bench['supervised_macro_f1']:.4f}",
        f"+{f1_delta:.4f} vs VADER",
        border=True,
        height="stretch",
        chart_data=f1_progression,
        chart_type="bar",
    )

# Sidebar controls grouped into compact bordered cards
with st.sidebar:
    with st.container(border=True, gap="small"):
        st.subheader("Stage 3 re-ranking", anchor=False)
        top_k = st.slider("Top-K results", min_value=3, max_value=10, value=5)
        use_mmr = st.toggle("MMR diversity re-ranking", value=True)
        mmr_lambda = st.slider(
            "MMR relevance weight (λ)",
            min_value=0.35,
            max_value=1.00,
            value=float(bundle.config.mmr_lambda),
            step=0.02,
            disabled=not use_mmr,
        )
        use_ucb = st.toggle("UCB cold-start bonus", value=True)
        ucb_alpha = st.slider(
            "UCB exploration (α)",
            min_value=0.0,
            max_value=0.40,
            value=float(bundle.config.ucb_exploration_alpha),
            step=0.02,
            disabled=not use_ucb,
        )

    with st.container(border=True, gap="small"):
        st.subheader("Dataset splits", anchor=False)
        st.caption(
            f"Train: **{summary['n_train_rows']:,}** pairs\n\n"
            f"Validation: **{summary['n_val_rows']:,}** pairs\n\n"
            f"Held-out Test: **{summary['n_test_rows']:,}** pairs"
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
            "Plumbing leak": "leaking pipe under kitchen sink need urgent plumber tonight",
            "AC warm air": "air conditioner blowing warm air loud humming noise",
            "Brake squeak": "car brakes squeaking loudly need mobile mechanic",
            "Deep cleaning": "move out deep cleaning for two bedroom apartment",
            "Breaker trip": "circuit breaker keeps tripping in living room electrician",
        }

        with st.container(border=True, gap="small"):
            selected_preset = st.segmented_control(
                "Quick sample queries",
                options=list(preset_queries.keys()),
                default="Plumbing leak",
            )
            default_q = preset_queries.get(selected_preset or "Plumbing leak")

            with st.form("query_inference_form", border=False):
                col_q, col_hood = st.columns([2.2, 1.0], gap="medium")
                with col_q:
                    query_text = st.text_input("Service request query", value=default_q)
                with col_hood:
                    hood_names = [h["name"] for h in NEIGHBORHOODS]
                    chosen_hood = st.selectbox("Neighborhood", options=hood_names, index=0)

                col_s, col_b, col_u, col_btn = st.columns(
                    [1.2, 1.0, 1.0, 0.9], gap="medium", vertical_alignment="bottom"
                )
                with col_s:
                    requested_slot = st.selectbox("Requested time slot", options=list(TIME_SLOTS), index=4)
                with col_b:
                    max_budget = st.number_input(
                        "Max hourly budget ($)", min_value=30.0, max_value=300.0, value=130.0, step=10.0
                    )
                with col_u:
                    is_urgent = st.checkbox("Urgent dispatch", value=True)
                with col_btn:
                    st.form_submit_button(
                        "Rank providers",
                        type="primary",
                        icon=":material/play_arrow:",
                        width="stretch",
                    )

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

        # Compact Top-3 Spotlight Cards
        top_spotlight = recs_df.head(3)
        if not top_spotlight.empty:
            spot_cols = st.columns(len(top_spotlight), gap="medium")
            for idx_col, (_, srow) in enumerate(top_spotlight.iterrows()):
                with spot_cols[idx_col]:
                    with st.container(border=True, gap="small", height="stretch"):
                        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
                            st.markdown(f"**#{int(srow['rank'])} {srow['business_name']}**")
                            st.badge(str(srow["category"]).replace("_", " "), color="blue")
                        st.caption(
                            f"Score **{srow['final_score']:.3f}** | Stage 1 rank **#{int(srow['stage1_rank'])}** | "
                            f"Semantic **{srow['semantic_match']:.2f}**"
                        )
                        st.caption(
                            f"Distance **{srow['distance_km']:.1f} km** | Rate **${srow['hourly_rate']:.0f}/hr** | "
                            f"Bayes rating **{srow['bayesian_rating']:.2f}** ({int(srow['review_count'])} revs)"
                        )

        # Balanced 2-card row: Ranked Slate Table + Feature Attribution Chart
        col_table, col_attr = st.columns([1.4, 1.0], gap="medium")
        with col_table:
            with st.container(border=True, gap="small", height="stretch"):
                st.subheader("Full ranked slate", anchor=False)
                st.dataframe(
                    recs_df,
                    height=265,
                    column_config={
                        "rank": st.column_config.NumberColumn("Rank", format="%d"),
                        "stage1_rank": st.column_config.NumberColumn("S1", format="%d"),
                        "provider_id": st.column_config.TextColumn("ID"),
                        "business_name": st.column_config.TextColumn("Provider", pinned=True),
                        "category": st.column_config.TextColumn("Category"),
                        "final_score": st.column_config.NumberColumn("Final", format="%.3f"),
                        "ltr_score": st.column_config.NumberColumn("LTR", format="%.3f"),
                        "ucb_bonus": st.column_config.NumberColumn("UCB", format="%.3f"),
                        "semantic_match": st.column_config.ProgressColumn(
                            "Semantic", min_value=0.0, max_value=1.0, format="%.2f"
                        ),
                        "distance_km": st.column_config.NumberColumn("Dist (km)", format="%.1f"),
                        "hourly_rate": st.column_config.NumberColumn("Rate", format="$%.0f"),
                        "bayesian_rating": st.column_config.NumberColumn("Rating", format="%.2f"),
                        "review_count": st.column_config.NumberColumn("Revs", format="%d"),
                        "slot_match": st.column_config.CheckboxColumn("Slot"),
                    },
                    hide_index=True,
                )

        with col_attr:
            with st.container(border=True, gap="small", height="stretch"):
                st.subheader("Ranking driver attribution", anchor=False)
                provider_options = {
                    f"#{r['rank']} {r['business_name']} ({r['provider_id']})": r["provider_id"]
                    for _, r in recs_df.iterrows()
                }
                chosen_label = st.selectbox(
                    "Inspect provider drivers",
                    options=list(provider_options.keys()),
                    label_visibility="collapsed",
                )
                chosen_pid = provider_options[chosen_label]
                driver_df = pd.DataFrame(
                    drivers_by_pid[chosen_pid], columns=["feature", "contribution"]
                )
                driver_df["direction"] = np.where(driver_df["contribution"] >= 0, "Positive", "Negative")

                attr_chart = style_light_chart(
                    alt.Chart(driver_df)
                    .mark_bar(cornerRadiusEnd=5, height=18)
                    .encode(
                        x=alt.X("contribution:Q", title="Feature contribution (coef × standardized x)"),
                        y=alt.Y("feature:N", sort="-x", title=None),
                        color=alt.Color(
                            "direction:N",
                            scale=alt.Scale(domain=["Positive", "Negative"], range=["#2563EB", "#D97706"]),
                            title=None,
                        ),
                        tooltip=["feature:N", alt.Tooltip("contribution:Q", format="+.4f")],
                    )
                    .properties(height=230)
                )
                st.altair_chart(attr_chart)

if tab_eval.open:
    with tab_eval:
        col_left, col_right = st.columns([1.2, 1.0], gap="medium")
        with col_left:
            with st.container(border=True, gap="small", height="stretch"):
                st.subheader("Held-out test ranking comparison", anchor=False)
                st.dataframe(
                    test_comp[["model", "ndcg@5", "ndcg@5_ci95", "ndcg@10", "mrr", "map@10", "precision@5"]],
                    height=180,
                    hide_index=True,
                )
                melt_df = test_comp.melt(
                    id_vars="model",
                    value_vars=["ndcg@5", "ndcg@10", "mrr", "map@10", "precision@5"],
                    var_name="metric",
                    value_name="score",
                )
                comp_chart = style_light_chart(
                    alt.Chart(melt_df)
                    .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                    .encode(
                        x=alt.X("metric:N", title="Ranking metric"),
                        y=alt.Y("score:Q", title="Score", scale=alt.Scale(domain=[0, 1.05])),
                        xOffset="model:N",
                        color=alt.Color(
                            "model:N",
                            title="Model",
                            scale=alt.Scale(range=["#2563EB", "#7C3AED", "#D97706", "#94A3B8"]),
                        ),
                        tooltip=["model:N", "metric:N", alt.Tooltip("score:Q", format=".4f")],
                    )
                    .properties(height=275)
                )
                st.altair_chart(comp_chart)

        with col_right:
            with st.container(border=True, gap="small", height="stretch"):
                st.subheader("Slice-based error analysis", anchor=False)
                st.dataframe(slices_df, height=180, hide_index=True)
                slice_chart = style_light_chart(
                    alt.Chart(slices_df)
                    .mark_bar(cornerRadiusEnd=5, color="#2563EB", height=20)
                    .encode(
                        x=alt.X("ndcg@5:Q", title="Test NDCG@5", scale=alt.Scale(domain=[0.5, 1.0])),
                        y=alt.Y("slice:N", sort="-x", title=None),
                        tooltip=["slice:N", "n_queries:Q", "ndcg@5:Q", "ndcg@10:Q", "map@10:Q"],
                    )
                    .properties(height=275)
                )
                st.altair_chart(slice_chart)

        with st.container(border=True, gap="small"):
            st.subheader("Top 12 validation permutation feature importances (NDCG@5 drop)", anchor=False)
            top_imp = imp_df.head(12).copy()
            top_imp["ci_low"] = np.maximum(0.0, top_imp["ndcg5_drop_mean"] - top_imp["ndcg5_drop_std"])
            top_imp["ci_high"] = top_imp["ndcg5_drop_mean"] + top_imp["ndcg5_drop_std"]

            bars = (
                alt.Chart(top_imp)
                .mark_bar(cornerRadiusEnd=5, color="#4F46E5", height=18)
                .encode(
                    x=alt.X("ndcg5_drop_mean:Q", title="Mean NDCG@5 drop when feature is permuted"),
                    y=alt.Y("feature:N", sort="-x", title=None),
                    tooltip=[
                        "feature:N",
                        alt.Tooltip("ndcg5_drop_mean:Q", format=".4f"),
                        alt.Tooltip("ndcg5_drop_std:Q", format=".4f"),
                    ],
                )
            )
            err_bars = (
                alt.Chart(top_imp)
                .mark_rule(color="#0F172A", strokeWidth=1.5)
                .encode(
                    x="ci_low:Q",
                    x2="ci_high:Q",
                    y=alt.Y("feature:N", sort="-x"),
                )
            )
            st.altair_chart(style_light_chart((bars + err_bars).properties(height=310)))

if tab_nlp.open:
    with tab_nlp:
        providers_df, _ = load_catalog_tables()

        col_sent, col_live = st.columns([1.0, 1.15], gap="medium")
        with col_sent:
            with st.container(border=True, gap="small", height="stretch"):
                st.subheader("Held-out provider sentiment benchmark", anchor=False)
                sent_df = pd.DataFrame(
                    [
                        {
                            "model": "VADER baseline",
                            "accuracy": sent_bench["vader_accuracy"],
                            "macro_f1": sent_bench["vader_macro_f1"],
                        },
                        {
                            "model": "Supervised TF-IDF + LR",
                            "accuracy": sent_bench["supervised_accuracy"],
                            "macro_f1": sent_bench["supervised_macro_f1"],
                        },
                    ]
                )
                st.dataframe(sent_df, height=110, hide_index=True)
                sent_melt = sent_df.melt(id_vars="model", var_name="metric", value_name="score")
                sent_chart = style_light_chart(
                    alt.Chart(sent_melt)
                    .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                    .encode(
                        x=alt.X("metric:N", title="Evaluation metric"),
                        y=alt.Y("score:Q", title="Score", scale=alt.Scale(domain=[0, 1.0])),
                        xOffset="model:N",
                        color=alt.Color(
                            "model:N",
                            title="Model",
                            scale=alt.Scale(range=["#2563EB", "#94A3B8"]),
                        ),
                        tooltip=["model:N", "metric:N", alt.Tooltip("score:Q", format=".4f")],
                    )
                    .properties(height=245)
                )
                st.altair_chart(sent_chart)

        with col_live:
            with st.container(border=True, gap="small", height="stretch"):
                st.subheader("Interactive review sentiment & ABSA inspector", anchor=False)
                with st.form("absa_inspector_form", border=False):
                    sample_rev = st.text_area(
                        "Review text",
                        value=(
                            "Technician arrived very late and kept us waiting. "
                            "However, the pipe repair quality was spotless and pricing was transparent."
                        ),
                        height=88,
                        label_visibility="collapsed",
                    )
                    st.form_submit_button("Analyze review", icon=":material/psychology:", type="primary")

                rev_input = pd.DataFrame([{"review_text": sample_rev}])
                scored_one = score_reviews_vader_and_absa(rev_input).iloc[0]
                sup_pol = float(bundle.sentiment_model.predict_polarity_score(pd.Series([sample_rev]))[0])

                m_cols = st.columns(2, gap="small")
                m_cols[0].metric("VADER compound", f"{scored_one['vader_compound']:+.3f}", border=True)
                m_cols[1].metric("Supervised ML polarity", f"{sup_pol:+.3f}", border=True)

                aspect_rows = []
                for asp in ["punctuality", "quality", "pricing", "communication"]:
                    val = scored_one[f"absa_{asp}"]
                    aspect_rows.append(
                        {
                            "aspect": asp.capitalize(),
                            "score": None if pd.isna(val) else round(float(val), 3),
                            "status": "Not mentioned" if pd.isna(val) else ("Positive" if val >= 0 else "Negative"),
                        }
                    )
                st.dataframe(pd.DataFrame(aspect_rows), height=178, hide_index=True)

        col_geo, col_cold = st.columns(2, gap="medium")
        with col_geo:
            with st.container(border=True, gap="small", height="stretch"):
                st.subheader("Provider spatial distribution", anchor=False)
                geo_chart = style_light_chart(
                    alt.Chart(providers_df)
                    .mark_circle(size=55, opacity=0.78)
                    .encode(
                        x=alt.X("longitude:Q", title="Longitude", scale=alt.Scale(zero=False)),
                        y=alt.Y("latitude:Q", title="Latitude", scale=alt.Scale(zero=False)),
                        color=alt.Color(
                            "geo_density:N",
                            title="Density",
                            scale=alt.Scale(domain=["dense", "sparse"], range=["#2563EB", "#D97706"]),
                        ),
                        tooltip=["business_name:N", "category:N", "neighborhood:N", "review_count:Q"],
                    )
                    .properties(height=270)
                )
                st.altair_chart(geo_chart)

        with col_cold:
            with st.container(border=True, gap="small", height="stretch"):
                st.subheader("Raw rating variance vs. review volume", anchor=False)
                rated = providers_df.dropna(subset=["observed_avg_rating"]).copy()
                rated["segment"] = np.where(rated["review_count"] <= 3, "Cold-start (<=3)", "Established")
                cold_chart = style_light_chart(
                    alt.Chart(rated)
                    .mark_circle(size=55, opacity=0.78)
                    .encode(
                        x=alt.X("review_count:Q", title="Review count"),
                        y=alt.Y("observed_avg_rating:Q", title="Raw average rating", scale=alt.Scale(domain=[1.5, 5.1])),
                        color=alt.Color(
                            "segment:N",
                            title="Segment",
                            scale=alt.Scale(domain=["Cold-start (<=3)", "Established"], range=["#D97706", "#4F46E5"]),
                        ),
                        tooltip=["business_name:N", "review_count:Q", "observed_avg_rating:Q"],
                    )
                    .properties(height=270)
                )
                st.altair_chart(cold_chart)
