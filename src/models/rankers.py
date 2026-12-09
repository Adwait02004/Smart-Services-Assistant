"""Ranking models: Heuristic Baseline, Pointwise Ridge, Pairwise LTR, and LambdaRank/GBDT."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge

try:
    from lightgbm import LGBMRanker  # type: ignore

    HAS_LIGHTGBM = True
except Exception:
    HAS_LIGHTGBM = False


@dataclass
class HeuristicWeightedRanker:
    """Domain heuristic baseline using rating, spatial decay, availability, and VADER."""

    w_rating: float = 0.25
    w_distance: float = 0.22
    w_availability: float = 0.18
    w_vader: float = 0.12
    w_semantic: float = 0.23
    name: str = "HeuristicWeightedBaseline"

    def fit(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None) -> "HeuristicWeightedRanker":
        return self

    def predict_from_df(self, df: pd.DataFrame) -> np.ndarray:
        """Compute deterministic weighted baseline score directly from engineered columns."""
        rating_norm = np.clip((df["bayesian_rating"].fillna(3.8) - 1.0) / 4.0, 0.0, 1.0)
        dist_score = df["spatial_decay_score"].fillna(0.0).to_numpy(dtype=float)
        avail_score = df["effective_availability"].fillna(0.5).to_numpy(dtype=float)
        vader_norm = np.clip((df["vader_weighted_mean"].fillna(0.0) + 1.0) / 2.0, 0.0, 1.0)
        sem_score = df["semantic_blend"].fillna(0.0).to_numpy(dtype=float)
        return (
            self.w_rating * rating_norm.to_numpy(dtype=float)
            + self.w_distance * dist_score
            + self.w_availability * avail_score
            + self.w_vader * vader_norm
            + self.w_semantic * sem_score
        )


@dataclass
class PointwiseRidgeRanker:
    """Regularized linear Learning-to-Rank baseline with exact feature contributions."""

    alpha: float = 10.0
    name: str = "PointwiseRidgeLTR"
    model: Ridge = field(init=False)

    def __post_init__(self) -> None:
        self.model = Ridge(alpha=self.alpha, random_state=42)

    def fit(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None) -> "PointwiseRidgeRanker":
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def explain_instance(self, x_row: np.ndarray, feature_names: list[str], top_k: int = 5) -> list[tuple[str, float]]:
        """Return top positive/negative linear contributions (coef_i * x_i)."""
        contribs = self.model.coef_ * x_row
        idx = np.argsort(np.abs(contribs))[::-1][:top_k]
        return [(feature_names[i], float(contribs[i])) for i in idx]


@dataclass
class PairwiseLogisticRanker:
    """Pairwise Learning-to-Rank trained on within-query preference pairs (i > j)."""

    C: float = 1.0
    max_pairs_per_query: int = 80
    random_state: int = 42
    name: str = "PairwiseLogisticLTR"
    model: LogisticRegression = field(init=False)

    def __post_init__(self) -> None:
        self.model = LogisticRegression(C=self.C, max_iter=1000, random_state=self.random_state)

    def _build_pairs(
        self,
        X: np.ndarray,
        y: np.ndarray,
        query_ids: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(self.random_state)
        diff_list: list[np.ndarray] = []
        label_list: list[int] = []

        unique_q = pd.unique(query_ids)
        for qid in unique_q:
            mask = np.where(query_ids == qid)[0]
            if len(mask) < 2:
                continue
            pairs: list[tuple[int, int]] = []
            for a_idx in range(len(mask)):
                for b_idx in range(a_idx + 1, len(mask)):
                    i, j = mask[a_idx], mask[b_idx]
                    if y[i] == y[j]:
                        continue
                    pairs.append((i, j))
            if not pairs:
                continue
            if len(pairs) > self.max_pairs_per_query:
                chosen = rng.choice(len(pairs), size=self.max_pairs_per_query, replace=False)
                pairs = [pairs[k] for k in chosen]
            for i, j in pairs:
                if y[i] > y[j]:
                    diff_list.append(X[i] - X[j])
                    label_list.append(1)
                    diff_list.append(X[j] - X[i])
                    label_list.append(0)
                else:
                    diff_list.append(X[j] - X[i])
                    label_list.append(1)
                    diff_list.append(X[i] - X[j])
                    label_list.append(0)

        return np.vstack(diff_list), np.asarray(label_list, dtype=int)

    def fit(self, X: np.ndarray, y: np.ndarray, query_ids: np.ndarray) -> "PairwiseLogisticRanker":
        x_pairs, y_pairs = self._build_pairs(X, y, query_ids)
        self.model.fit(x_pairs, y_pairs)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return linear decision score w^T x (monotonic with pairwise win probability)."""
        return self.model.decision_function(X)

    def explain_instance(self, x_row: np.ndarray, feature_names: list[str], top_k: int = 5) -> list[tuple[str, float]]:
        contribs = self.model.coef_.ravel() * x_row
        idx = np.argsort(np.abs(contribs))[::-1][:top_k]
        return [(feature_names[i], float(contribs[i])) for i in idx]


@dataclass
class GradientBoostedRanker:
    """Tree-based LTR: uses LightGBM LambdaRank if available, else HistGradientBoosting."""

    random_state: int = 42
    learning_rate: float = 0.05
    max_iter: int = 220
    max_depth: int = 6
    name: str = field(init=False)
    model: Any = field(init=False)
    using_lambdarank: bool = field(init=False)

    def __post_init__(self) -> None:
        if HAS_LIGHTGBM:
            self.using_lambdarank = True
            self.name = "LightGBMLambdaRank"
            self.model = LGBMRanker(
                objective="lambdarank",
                metric="ndcg",
                n_estimators=self.max_iter,
                learning_rate=self.learning_rate,
                num_leaves=31,
                max_depth=self.max_depth,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=self.random_state,
                verbose=-1,
            )
        else:
            self.using_lambdarank = False
            self.name = "HistGradientBoostingLTR"
            self.model = HistGradientBoostingRegressor(
                learning_rate=self.learning_rate,
                max_iter=self.max_iter,
                max_depth=self.max_depth,
                min_samples_leaf=20,
                l2_regularization=1.0,
                random_state=self.random_state,
            )

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        query_ids: np.ndarray | None = None,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        query_ids_val: np.ndarray | None = None,
    ) -> "GradientBoostedRanker":
        if self.using_lambdarank:
            if query_ids is None:
                raise ValueError("query_ids are required for LightGBM LambdaRank.")
            group_sizes = pd.Series(query_ids).groupby(query_ids, sort=False).size().to_numpy()
            fit_kwargs: dict[str, Any] = {"group": group_sizes}
            if X_val is not None and y_val is not None and query_ids_val is not None:
                val_groups = pd.Series(query_ids_val).groupby(query_ids_val, sort=False).size().to_numpy()
                fit_kwargs["eval_set"] = [(X_val, y_val)]
                fit_kwargs["eval_group"] = [val_groups]
                fit_kwargs["eval_at"] = [5, 10]
            self.model.fit(X, y.astype(int), **fit_kwargs)
        else:
            self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def compute_permutation_importance(
        self,
        X_val: np.ndarray,
        y_val: np.ndarray,
        feature_names: list[str],
        n_repeats: int = 5,
    ) -> pd.DataFrame:
        """Compute model-agnostic permutation importance on held-out validation data."""
        res = permutation_importance(
            self.model,
            X_val,
            y_val,
            n_repeats=n_repeats,
            random_state=self.random_state,
            scoring="r2" if not self.using_lambdarank else None,
        )
        imp_df = pd.DataFrame(
            {
                "feature": feature_names,
                "importance_mean": res.importances_mean,
                "importance_std": res.importances_std,
            }
        ).sort_values("importance_mean", ascending=False)
        return imp_df.reset_index(drop=True)
