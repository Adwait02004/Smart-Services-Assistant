# Smart Local Services Recommendation & Learning-to-Rank Engine

An intermediate-to-advanced **AI / Data Science / Machine Learning** recommendation and ranking system for matching natural-language local service requests with service providers.

Rather than relying on a basic weighted formula or web UI wrapper, this project implements a **three-stage industry-style ranking architecture** with multi-level NLP, zero-leakage feature engineering, multiple Learning-to-Rank (LTR) paradigms, diversity/cold-start re-ranking, and bootstrap-validated offline evaluation.

---

## System Architecture

```
User Query + Geo + Budget + Urgency
   │
   ▼
[Stage 1: Hybrid Candidate Retrieval]  (src/nlp/semantic_retrieval.py)
   ├── TF-IDF (1–2 n-grams) Lexical Cosine Similarity
   ├── TruncatedSVD (LSA) Latent Semantic Space Cosine Similarity
   └── Haversine Geospatial Radius Gate & Spatial Decay Prior
   │
   ▼
[NLP & Feature Engineering Pipeline]    (src/nlp/sentiment.py, src/features/engineering.py)
   ├── VADER Lexicon Baseline Polarity
   ├── Aspect-Based Sentiment Analysis (ABSA): punctuality, quality, pricing, communication
   ├── Supervised TF-IDF + LogisticRegression Review Sentiment (trained on disjoint provider fold)
   ├── Exponential Time-Decay & Credibility Weighting on Reviews
   ├── Empirical Bayes Rating Smoothing (cold-start shrinkage)
   ├── Urgency × Distance & Urgency × Punctuality Interaction Features
   └── Zero-Leakage ColumnTransformer (Imputer + StandardScaler + OneHotEncoder fit strictly on train)
   │
   ▼
[Stage 2: Learning-to-Rank Models]     (src/models/rankers.py)
   ├── HeuristicWeightedBaseline (legacy weighted rating + distance + availability + VADER)
   ├── PointwiseRidgeLTR (L2-regularized linear ranker + exact instance explanations)
   ├── PairwiseLogisticLTR (within-query preference pairs i > j)
   └── GradientBoostedRanker (LightGBM LambdaRank when available, else HistGradientBoostingLTR)
   │
   ▼
[Stage 3: Post-Processing & Explainability] (src/models/reranker.py)
   ├── Upper Confidence Bound (UCB) Cold-Start Exploration Bonus
   ├── Maximal Marginal Relevance (MMR) Diversity Re-ranking
   └── Per-Recommendation Feature Attribution Breakdown
```

---

## Project Structure

```
├── pyproject.toml
├── requirements.txt
├── src/
│   ├── config.py                     # Domain constants, aspect lexicons, pipeline hyperparams
│   ├── pipeline.py                   # End-to-end training, evaluation, and CLI inference
│   ├── data/generate_dataset.py      # Reproducible providers, reviews & graded-relevance dataset
│   ├── nlp/
│   │   ├── sentiment.py              # VADER, ABSA, supervised sentiment, time-decay aggregation
│   │   └── semantic_retrieval.py     # TF-IDF + LSA semantic retrieval & Haversine distance
│   ├── features/engineering.py       # Domain/interaction features & zero-leakage ColumnTransformer
│   ├── models/
│   │   ├── rankers.py                # Heuristic, Pointwise Ridge, Pairwise LTR, LambdaRank/GBDT
│   │   └── reranker.py               # UCB cold-start bonus, MMR diversity, explanations
│   └── evaluation/metrics.py         # NDCG@K, MRR, MAP@K, P@K, 95% Bootstrap CIs, slice analysis
├── notebooks/
│   └── 01_eda_nlp_and_ranking_experiments.ipynb
├── streamlit_app.py                  # Python-only ML evaluation & recommendation workbench
└── tests/
    ├── test_features_and_leakage.py
    ├── test_nlp_sentiment.py
    └── test_ranking_and_metrics.py
```

---

## Quick Start

### 1. Create Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

### 2. Train, Evaluate & Compare All Ranking Models
```powershell
.\.venv\Scripts\python.exe -m src.pipeline train
```

### 3. Run Live 3-Stage Recommendation & Explanation Inference
```powershell
.\.venv\Scripts\python.exe -m src.pipeline recommend `
  --query "burst pipe leaking under kitchen sink tonight" `
  --lat 37.7749 --lon -122.4194 --urgent --budget 130 --top-k 5
```

### 4. Launch the Python-Only Streamlit ML Workbench
```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

### 5. Run Automated Tests
```powershell
.\.venv\Scripts\pytest.exe -v
```

---

## Verified Benchmark Highlights

*Evaluated on query-grouped held-out splits (`15,750` train / `3,375` val / `3,375` test rows) with 95% query-level bootstrap confidence intervals.*

| Model | NDCG@5 (95% CI) | NDCG@10 | MRR | MAP@10 | Precision@5 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **HistGradientBoostingLTR** | **0.8919** `[0.8745, 0.9087]` | **0.9143** | **0.9963** | **0.8486** | **0.9807** |
| PairwiseLogisticLTR | 0.7436 `[0.7250, 0.7628]` | 0.8100 | 0.9617 | 0.7132 | 0.8741 |
| PointwiseRidgeLTR | 0.7325 `[0.7095, 0.7540]` | 0.8025 | 0.9654 | 0.7065 | 0.8667 |
| HeuristicWeightedBaseline | 0.7318 `[0.7063, 0.7616]` | 0.7567 | 0.9272 | 0.5728 | 0.7763 |

- **Held-Out Provider Sentiment Benchmark:** Supervised TF-IDF + Logistic Regression achieved `0.8539` accuracy / `0.8494` macro-F1 vs. VADER baseline (`0.6351` accuracy / `0.5363` macro-F1).
- **Notebook Analysis:** See [`notebooks/01_eda_nlp_and_ranking_experiments.ipynb`](notebooks/01_eda_nlp_and_ranking_experiments.ipynb) for EDA plots, aspect sentiment distributions, slice analysis, and feature importances.

