"""Central configuration, domain constants, and reproducible paths."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FIGURES_DIR = ARTIFACTS_DIR / "figures"

RANDOM_SEED = 42

SERVICE_CATEGORIES: tuple[str, ...] = (
    "plumbing",
    "electrical",
    "hvac",
    "cleaning",
    "appliance_repair",
    "carpentry",
    "landscaping",
    "auto_mechanic",
)

# Domain-grounded aspect keywords for Aspect-Based Sentiment Analysis (ABSA)
ASPECT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "punctuality": (
        "on time",
        "punctual",
        "late",
        "delayed",
        "prompt",
        "arrived",
        "schedule",
        "early",
        "waiting",
        "no show",
        "fast",
        "quick",
    ),
    "quality": (
        "quality",
        "fixed",
        "repair",
        "clean",
        "thorough",
        "professional",
        "skilled",
        "messy",
        "broken",
        "craftsmanship",
        "workmanship",
        "leak",
        "diagnosis",
    ),
    "pricing": (
        "price",
        "pricing",
        "cost",
        "expensive",
        "cheap",
        "affordable",
        "overcharged",
        "fair",
        "quote",
        "estimate",
        "transparent",
        "fee",
        "value",
    ),
    "communication": (
        "communication",
        "explained",
        "responsive",
        "polite",
        "rude",
        "helpful",
        "clear",
        "updated",
        "ignored",
        "courteous",
        "friendly",
    ),
}

TIME_SLOTS: tuple[str, ...] = (
    "morning",
    "afternoon",
    "evening",
    "weekend",
    "emergency_24_7",
)


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration parameters for data generation, NLP, retrieval, and LTR."""

    seed: int = RANDOM_SEED
    n_providers: int = 320
    n_queries: int = 900
    candidates_per_query: int = 25
    retrieval_top_k: int = 25
    lsa_components: int = 48
    bayesian_prior_weight: float = 8.0
    distance_decay_km: float = 8.0
    review_halflife_days: float = 180.0
    mmr_lambda: float = 0.78
    ucb_exploration_alpha: float = 0.12
    bootstrap_samples: int = 400
    aspect_names: tuple[str, ...] = field(
        default_factory=lambda: tuple(ASPECT_KEYWORDS.keys())
    )
