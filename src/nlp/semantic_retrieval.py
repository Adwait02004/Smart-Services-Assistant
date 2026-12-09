"""Stage 1 Hybrid Candidate Retrieval: Lexical TF-IDF + LSA Semantic Space + Geospatial Gate."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize


def haversine_km(
    lat1: np.ndarray | float,
    lon1: np.ndarray | float,
    lat2: np.ndarray | float,
    lon2: np.ndarray | float,
) -> np.ndarray:
    """Vectorized Haversine distance in kilometers."""
    r = 6371.0
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = np.radians(np.asarray(lat2) - np.asarray(lat1))
    dl = np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def build_provider_corpus(
    providers_df: pd.DataFrame,
    reviews_df: pd.DataFrame | None = None,
    max_reviews_per_provider: int = 8,
) -> pd.Series:
    """Concatenate provider profile metadata and recent review snippets into a searchable corpus."""
    review_snippets: dict[str, str] = {}
    if reviews_df is not None and not reviews_df.empty:
        sorted_revs = reviews_df.sort_values("days_ago", ascending=True)
        for pid, grp in sorted_revs.groupby("provider_id"):
            snippets = grp["review_text"].head(max_reviews_per_provider).astype(str).tolist()
            review_snippets[str(pid)] = " ".join(snippets)

    texts: list[str] = []
    for _, row in providers_df.iterrows():
        pid = str(row["provider_id"])
        cat_clean = str(row["category"]).replace("_", " ")
        specs_clean = str(row["sub_specialties"]).replace("|", ", ")
        desc = str(row["description"])
        rev_txt = review_snippets.get(pid, "")
        texts.append(f"{cat_clean} {specs_clean} {desc} {rev_txt}".strip())
    return pd.Series(texts, index=providers_df.index)


class SemanticRetriever:
    """Two-view (TF-IDF lexical + TruncatedSVD LSA semantic) candidate retriever."""

    def __init__(self, n_components: int = 48, random_state: int = 42) -> None:
        self.n_components = n_components
        self.random_state = random_state
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=6000,
            stop_words="english",
            sublinear_tf=True,
        )
        self.svd = TruncatedSVD(n_components=n_components, random_state=random_state)
        self._provider_ids: np.ndarray | None = None
        self._provider_id_to_idx: dict[str, int] = {}
        self._tfidf_matrix = None
        self._lsa_matrix: np.ndarray | None = None
        self._providers_df: pd.DataFrame | None = None

    def fit(
        self,
        providers_df: pd.DataFrame,
        reviews_df: pd.DataFrame | None = None,
    ) -> "SemanticRetriever":
        """Fit TF-IDF + SVD index over the provider catalog."""
        self._providers_df = providers_df.reset_index(drop=True).copy()
        corpus = build_provider_corpus(self._providers_df, reviews_df=reviews_df)
        self._tfidf_matrix = self.vectorizer.fit_transform(corpus)

        n_comp = min(self.n_components, max(2, self._tfidf_matrix.shape[1] - 1), len(corpus) - 1)
        if n_comp != self.svd.n_components:
            self.svd = TruncatedSVD(n_components=n_comp, random_state=self.random_state)

        lsa_raw = self.svd.fit_transform(self._tfidf_matrix)
        self._lsa_matrix = normalize(lsa_raw, norm="l2")
        self._provider_ids = self._providers_df["provider_id"].to_numpy()
        self._provider_id_to_idx = {str(pid): idx for idx, pid in enumerate(self._provider_ids)}
        return self

    def score_query_provider_pairs(
        self,
        queries: pd.Series,
        provider_ids: pd.Series,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute (tfidf_cosine, lsa_cosine) for aligned query text and provider_id series."""
        if self._tfidf_matrix is None or self._lsa_matrix is None:
            raise RuntimeError("SemanticRetriever must be fitted before scoring pairs.")

        unique_queries = queries.fillna("").astype(str).unique().tolist()
        q_to_row = {q: i for i, q in enumerate(unique_queries)}
        q_tfidf = self.vectorizer.transform(unique_queries)
        q_lsa = normalize(self.svd.transform(q_tfidf), norm="l2")

        # Precompute full query x provider matrices once per unique query batch
        sim_tfidf_mat = cosine_similarity(q_tfidf, self._tfidf_matrix)
        sim_lsa_mat = q_lsa @ self._lsa_matrix.T

        tfidf_scores = np.zeros(len(queries), dtype=float)
        lsa_scores = np.zeros(len(queries), dtype=float)

        for i, (q_txt, pid) in enumerate(zip(queries.fillna("").astype(str), provider_ids.astype(str))):
            p_idx = self._provider_id_to_idx.get(pid)
            if p_idx is None:
                continue
            q_idx = q_to_row[q_txt]
            tfidf_scores[i] = float(sim_tfidf_mat[q_idx, p_idx])
            lsa_scores[i] = float(sim_lsa_mat[q_idx, p_idx])

        return tfidf_scores, lsa_scores

    def retrieve_candidates(
        self,
        query_text: str,
        user_lat: float,
        user_lon: float,
        top_k: int = 25,
        max_radius_km: float = 35.0,
    ) -> pd.DataFrame:
        """Stage 1 retrieval: combine semantic + lexical + spatial proximity to select top-K candidates."""
        if self._providers_df is None or self._tfidf_matrix is None or self._lsa_matrix is None:
            raise RuntimeError("SemanticRetriever must be fitted before retrieve_candidates.")

        q_tfidf = self.vectorizer.transform([query_text])
        q_lsa = normalize(self.svd.transform(q_tfidf), norm="l2")

        tfidf_sim = cosine_similarity(q_tfidf, self._tfidf_matrix).ravel()
        lsa_sim = (q_lsa @ self._lsa_matrix.T).ravel()
        dist_km = haversine_km(
            user_lat,
            user_lon,
            self._providers_df["latitude"].to_numpy(dtype=float),
            self._providers_df["longitude"].to_numpy(dtype=float),
        )

        spatial_prior = np.exp(-dist_km / 10.0)
        stage1_score = 0.45 * lsa_sim + 0.35 * tfidf_sim + 0.20 * spatial_prior

        out = self._providers_df.copy()
        out["tfidf_cosine"] = tfidf_sim
        out["lsa_cosine"] = lsa_sim
        out["distance_km"] = dist_km
        out["stage1_score"] = stage1_score

        within_radius = out[out["distance_km"] <= max_radius_km]
        pool = within_radius if len(within_radius) >= top_k else out
        return pool.sort_values("stage1_score", ascending=False).head(top_k).reset_index(drop=True)

    @property
    def provider_embeddings(self) -> np.ndarray:
        """Normalized LSA embeddings for provider diversity re-ranking (MMR)."""
        if self._lsa_matrix is None:
            raise RuntimeError("SemanticRetriever is not fitted.")
        return self._lsa_matrix

    def get_embedding_for_provider(self, provider_id: str) -> np.ndarray:
        """Return normalized LSA vector for a given provider_id."""
        if self._lsa_matrix is None:
            raise RuntimeError("SemanticRetriever is not fitted.")
        idx = self._provider_id_to_idx[str(provider_id)]
        return self._lsa_matrix[idx]
