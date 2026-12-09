"""Multi-level review sentiment pipeline: VADER, Aspect-Based Sentiment, and Supervised ML.

Implements:
1. VADER lexicon scoring (baseline NLP signal).
2. Sentence-level Aspect-Based Sentiment Analysis (ABSA) across punctuality,
   quality, pricing, and communication.
3. Supervised TF-IDF + Logistic Regression sentiment classifier trained strictly
   on training-fold reviews to avoid data leakage.
4. Exponential time-decay & review-credibility weighted provider aggregation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer  # type: ignore

    HAS_VADER_PKG = True
except ImportError:
    HAS_VADER_PKG = False

    class SentimentIntensityAnalyzer:  # type: ignore[no-redef]
        """Self-contained VADER-style valence/negation/booster analyzer fallback."""

        _LEXICON: dict[str, float] = {
            "prompt": 1.6, "punctual": 1.8, "quick": 1.4, "fast": 1.4,
            "top-notch": 2.4, "skilled": 1.9, "clean": 1.7, "cleanly": 1.7,
            "spotless": 2.2, "durable": 1.7, "thorough": 1.8, "professional": 1.8,
            "transparent": 1.7, "fair": 1.6, "great": 2.1, "excellent": 2.5,
            "polite": 1.8, "friendly": 1.9, "courteous": 1.8, "responsive": 1.7,
            "helpful": 1.8, "clearly": 1.2, "fixed": 1.4, "adequate": 0.6,
            "reliable": 1.8, "best": 2.3, "value": 1.3,
            "late": -1.7, "delayed": -1.6, "waiting": -1.2, "missed": -1.8,
            "rushed": -1.6, "messy": -1.9, "failed": -2.1, "disappointing": -2.1,
            "broken": -2.0, "expensive": -1.5, "overcharged": -2.3, "steep": -1.3,
            "poor": -2.0, "dismissive": -1.9, "hard": -0.9, "rude": -2.4,
            "lacked": -1.4, "surprise": -0.6, "worst": -2.6, "terrible": -2.5,
        }
        _NEGATIONS: frozenset[str] = frozenset({
            "not", "no", "never", "neither", "nor", "without", "wasn't", "didn't", "won't", "can't"
        })
        _BOOSTERS: dict[str, float] = {
            "very": 0.293, "extremely": 0.35, "really": 0.293, "reasonably": -0.15, "slightly": -0.25
        }

        def polarity_scores(self, text: str) -> dict[str, float]:
            tokens = re.findall(r"[a-zA-Z0-9'-]+", text.lower())
            valences: list[float] = []
            for idx, tok in enumerate(tokens):
                score = self._LEXICON.get(tok)
                if score is None:
                    continue
                if idx > 0 and tokens[idx - 1] in self._BOOSTERS:
                    b = self._BOOSTERS[tokens[idx - 1]]
                    score += b if score > 0 else -b
                window = tokens[max(0, idx - 3) : idx]
                if any(w in self._NEGATIONS for w in window):
                    score *= -0.74
                valences.append(score)

            if not valences:
                return {"neg": 0.0, "neu": 1.0, "pos": 0.0, "compound": 0.0}
            raw_sum = float(sum(valences)) + 0.292 * min(text.count("!"), 4) * (1.0 if sum(valences) >= 0 else -1.0)
            compound = raw_sum / float(np.sqrt(raw_sum * raw_sum + 15.0))
            pos_sum = sum(v for v in valences if v > 0)
            neg_sum = abs(sum(v for v in valences if v < 0))
            total = pos_sum + neg_sum + max(1.0, float(len(tokens) - len(valences)))
            return {
                "neg": round(neg_sum / total, 3),
                "neu": round(1.0 - (pos_sum + neg_sum) / total, 3),
                "pos": round(pos_sum / total, 3),
                "compound": round(float(np.clip(compound, -1.0, 1.0)), 4),
            }

from src.config import ASPECT_KEYWORDS


_SENTENCE_SPLIT_RE = re.compile(r"[.!?;]+")


def compute_review_weights(
    reviews_df: pd.DataFrame,
    halflife_days: float = 180.0,
) -> np.ndarray:
    """Compute credibility and exponential recency-decay weights per review."""
    days = reviews_df["days_ago"].to_numpy(dtype=float)
    verified = reviews_df["verified_booking"].to_numpy(dtype=float)
    helpful = np.log1p(np.maximum(reviews_df["helpful_votes"].to_numpy(dtype=float), 0.0))

    decay_const = halflife_days / np.log(2.0)
    recency_weight = np.exp(-np.maximum(days, 0.0) / decay_const)
    credibility_weight = 1.0 + 0.35 * verified + 0.15 * helpful
    return recency_weight * credibility_weight


def score_reviews_vader_and_absa(
    reviews_df: pd.DataFrame,
    analyzer: SentimentIntensityAnalyzer | None = None,
) -> pd.DataFrame:
    """Score each review with VADER compound polarity and aspect-specific sentiment."""
    vader = analyzer or SentimentIntensityAnalyzer()
    records: list[dict[str, float]] = []

    for text in reviews_df["review_text"].fillna("").astype(str):
        overall_compound = float(vader.polarity_scores(text)["compound"])
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]

        aspect_scores: dict[str, list[float]] = {k: [] for k in ASPECT_KEYWORDS}
        for sent in sentences:
            sent_lower = sent.lower()
            sent_pol = float(vader.polarity_scores(sent)["compound"])
            for aspect, kws in ASPECT_KEYWORDS.items():
                if any(kw in sent_lower for kw in kws):
                    aspect_scores[aspect].append(sent_pol)

        row: dict[str, float] = {"vader_compound": overall_compound}
        for aspect, vals in aspect_scores.items():
            row[f"absa_{aspect}"] = float(np.mean(vals)) if vals else np.nan
        records.append(row)

    scored = pd.DataFrame(records, index=reviews_df.index)
    return pd.concat([reviews_df, scored], axis=1)


@dataclass
class SentimentBenchmarkReport:
    """Comparison metrics between VADER lexicon and supervised TF-IDF sentiment."""

    vader_accuracy: float
    vader_macro_f1: float
    supervised_accuracy: float
    supervised_macro_f1: float


class SupervisedReviewSentimentModel:
    """Supervised TF-IDF + Logistic Regression classifier for domain review polarity."""

    def __init__(self, max_features: int = 4000, random_state: int = 42) -> None:
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=max_features,
            min_df=2,
            sublinear_tf=True,
        )
        self.classifier = LogisticRegression(
            max_iter=1000,
            C=2.0,
            class_weight="balanced",
            random_state=random_state,
        )
        self._is_fitted = False

    def fit(self, texts: pd.Series, labels: pd.Series) -> "SupervisedReviewSentimentModel":
        """Fit TF-IDF and classifier strictly on training-fold reviews."""
        x_train = self.vectorizer.fit_transform(texts.fillna("").astype(str))
        self.classifier.fit(x_train, labels.to_numpy(dtype=int))
        self._is_fitted = True
        return self

    def predict_classes(self, texts: pd.Series) -> np.ndarray:
        """Predict discrete sentiment classes {0: neg, 1: neutral, 2: pos}."""
        if not self._is_fitted:
            raise RuntimeError("SupervisedReviewSentimentModel must be fitted before calling predict_classes.")
        x = self.vectorizer.transform(texts.fillna("").astype(str))
        return self.classifier.predict(x)

    def predict_polarity_score(self, texts: pd.Series) -> np.ndarray:
        """Return continuous polarity in [-1, 1] as P(positive) - P(negative)."""
        if not self._is_fitted:
            raise RuntimeError("SupervisedReviewSentimentModel must be fitted before calling predict_polarity_score.")
        x = self.vectorizer.transform(texts.fillna("").astype(str))
        probs = self.classifier.predict_proba(x)
        classes = list(self.classifier.classes_)
        pos_idx = classes.index(2) if 2 in classes else -1
        neg_idx = classes.index(0) if 0 in classes else 0
        return probs[:, pos_idx] - probs[:, neg_idx]

    @staticmethod
    def vader_to_class(vader_compound: np.ndarray) -> np.ndarray:
        """Map VADER compound score to 3-class polarity using standard thresholds."""
        preds = np.ones(len(vader_compound), dtype=int)
        preds[vader_compound >= 0.05] = 2
        preds[vader_compound <= -0.05] = 0
        return preds

    def evaluate_against_vader(
        self,
        test_reviews: pd.DataFrame,
    ) -> SentimentBenchmarkReport:
        """Benchmark supervised sentiment model vs. VADER on held-out reviews."""
        y_true = test_reviews["sentiment_label"].to_numpy(dtype=int)
        sup_preds = self.predict_classes(test_reviews["review_text"])
        if "vader_compound" in test_reviews.columns:
            v_scores = test_reviews["vader_compound"].to_numpy(dtype=float)
        else:
            vader = SentimentIntensityAnalyzer()
            v_scores = np.array(
                [vader.polarity_scores(str(t))["compound"] for t in test_reviews["review_text"]]
            )
        v_preds = self.vader_to_class(v_scores)

        return SentimentBenchmarkReport(
            vader_accuracy=float(accuracy_score(y_true, v_preds)),
            vader_macro_f1=float(f1_score(y_true, v_preds, average="macro")),
            supervised_accuracy=float(accuracy_score(y_true, sup_preds)),
            supervised_macro_f1=float(f1_score(y_true, sup_preds, average="macro")),
        )


def aggregate_provider_sentiment(
    scored_reviews_df: pd.DataFrame,
    all_provider_ids: pd.Series,
    halflife_days: float = 180.0,
) -> pd.DataFrame:
    """Aggregate review-level VADER, supervised, and ABSA scores per provider.

    Uses credibility + exponential recency decay weighting. Preserves NaN for
    zero-review providers or unmentioned aspects so downstream imputation is
    learned strictly on training splits.
    """
    base = pd.DataFrame({"provider_id": all_provider_ids.unique()})
    if scored_reviews_df.empty:
        for col in [
            "vader_weighted_mean",
            "vader_recent_std",
            "supervised_sentiment_mean",
            *[f"absa_{k}_mean" for k in ASPECT_KEYWORDS],
        ]:
            base[col] = np.nan
        return base

    df = scored_reviews_df.copy()
    df["_weight"] = compute_review_weights(df, halflife_days=halflife_days)

    rows: list[dict[str, float | str]] = []
    for pid, grp in df.groupby("provider_id"):
        w = grp["_weight"].to_numpy(dtype=float)
        w_sum = float(np.sum(w)) if np.sum(w) > 0 else 1.0

        v_vals = grp["vader_compound"].to_numpy(dtype=float)
        v_mean = float(np.sum(w * v_vals) / w_sum)
        v_std = float(np.std(v_vals)) if len(v_vals) > 1 else 0.0

        sup_mean = np.nan
        if "supervised_polarity" in grp.columns:
            s_vals = grp["supervised_polarity"].to_numpy(dtype=float)
            sup_mean = float(np.sum(w * s_vals) / w_sum)

        rec: dict[str, float | str] = {
            "provider_id": pid,
            "vader_weighted_mean": v_mean,
            "vader_recent_std": v_std,
            "supervised_sentiment_mean": sup_mean,
        }

        for aspect in ASPECT_KEYWORDS:
            col = f"absa_{aspect}"
            mask = grp[col].notna().to_numpy()
            if np.any(mask):
                a_vals = grp.loc[mask, col].to_numpy(dtype=float)
                a_w = w[mask]
                a_w_sum = float(np.sum(a_w)) if np.sum(a_w) > 0 else 1.0
                rec[f"{col}_mean"] = float(np.sum(a_w * a_vals) / a_w_sum)
            else:
                rec[f"{col}_mean"] = np.nan

        rows.append(rec)

    agg_df = pd.DataFrame(rows)
    return base.merge(agg_df, on="provider_id", how="left")
