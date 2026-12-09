"""Realistic synthetic local-services dataset generator for LTR and NLP benchmarking.

Generates three normalized tables with zero target leakage:
1. providers.csv: Provider profiles, geo-coordinates, pricing, availability, and missingness.
2. reviews.csv: Timestamped multi-aspect customer reviews with domain nuances.
3. interactions.csv: Query-provider candidate pairs with graded relevance (0..3).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import DATA_DIR, PipelineConfig, SERVICE_CATEGORIES, TIME_SLOTS


CATEGORY_SPECS: dict[str, dict[str, Any]] = {
    "plumbing": {
        "specialties": [
            "burst pipe repair",
            "drain unclogging",
            "water heater installation",
            "faucet and sink replacement",
            "sewer line inspection",
        ],
        "rate_range": (65.0, 145.0),
        "adjacent": ("hvac", "appliance_repair"),
        "query_templates": [
            "leaking pipe under kitchen sink need plumber {slot_hint}",
            "clogged bathroom drain overflowing need {urgency_hint} help",
            "water heater not heating water properly {slot_hint}",
            "need reliable plumber for faucet installation and pipe check",
        ],
    },
    "electrical": {
        "specialties": [
            "circuit breaker panel upgrade",
            "outlet and wiring repair",
            "ceiling fan and lighting install",
            "ev charger setup",
            "power outage diagnostics",
        ],
        "rate_range": (70.0, 155.0),
        "adjacent": ("hvac", "appliance_repair"),
        "query_templates": [
            "breaker keeps tripping in living room need electrician {slot_hint}",
            "sparks from wall outlet {urgency_hint} electrical inspection",
            "install recessed lighting and ceiling fan {slot_hint}",
            "home ev charger wiring installation quote",
        ],
    },
    "hvac": {
        "specialties": [
            "ac compressor repair",
            "furnace tune up",
            "duct cleaning and airflow",
            "smart thermostat installation",
            "refrigerant recharge",
        ],
        "rate_range": (75.0, 165.0),
        "adjacent": ("electrical", "appliance_repair"),
        "query_templates": [
            "air conditioner blowing warm air loud humming {urgency_hint}",
            "furnace stopped working cold house {slot_hint}",
            "hvac duct cleaning and seasonal tune up",
            "smart thermostat wiring and cooling inspection {slot_hint}",
        ],
    },
    "cleaning": {
        "specialties": [
            "deep home sanitization",
            "move out apartment cleaning",
            "carpet and upholstery steam",
            "post renovation dust removal",
            "eco friendly office cleaning",
        ],
        "rate_range": (35.0, 85.0),
        "adjacent": ("landscaping",),
        "query_templates": [
            "deep cleaning for two bedroom apartment {slot_hint}",
            "move out cleaning kitchen oven and carpet steam",
            "eco friendly house cleaner available {slot_hint}",
            "urgent post party mess cleanup {urgency_hint}",
        ],
    },
    "appliance_repair": {
        "specialties": [
            "washing machine drum repair",
            "refrigerator cooling fix",
            "dishwasher drainage repair",
            "gas oven ignition fix",
            "dryer heating element replacement",
        ],
        "rate_range": (55.0, 130.0),
        "adjacent": ("electrical", "plumbing"),
        "query_templates": [
            "refrigerator not cooling food spoiling {urgency_hint}",
            "washing machine leaking water during spin cycle {slot_hint}",
            "dishwasher not draining standing water repair",
            "oven igniter clicking and not heating {slot_hint}",
        ],
    },
    "carpentry": {
        "specialties": [
            "custom cabinet repair",
            "door frame and lock alignment",
            "hardwood floor patching",
            "deck railing restoration",
            "shelving and wardrobe build",
        ],
        "rate_range": (50.0, 120.0),
        "adjacent": ("landscaping", "cleaning"),
        "query_templates": [
            "front door frame swollen won't latch {urgency_hint}",
            "custom kitchen cabinet hinge and drawer repair {slot_hint}",
            "build floating wall shelves and fix squeaky wood floor",
            "wooden deck railing loose boards repair {slot_hint}",
        ],
    },
    "landscaping": {
        "specialties": [
            "lawn mowing and edging",
            "tree trimming and stump care",
            "sprinkler irrigation repair",
            "garden bed mulching",
            "storm debris yard cleanup",
        ],
        "rate_range": (40.0, 105.0),
        "adjacent": ("carpentry", "cleaning"),
        "query_templates": [
            "overgrown backyard lawn mowing and hedge trimming {slot_hint}",
            "broken underground sprinkler head flooding yard {urgency_hint}",
            "fallen tree branches storm yard cleanup {slot_hint}",
            "seasonal garden mulching and weed control",
        ],
    },
    "auto_mechanic": {
        "specialties": [
            "mobile brake pad replacement",
            "battery jump and alternator fix",
            "check engine obd diagnostics",
            "oil change and fluid flush",
            "starter motor replacement",
        ],
        "rate_range": (65.0, 150.0),
        "adjacent": ("electrical",),
        "query_templates": [
            "car brakes squeaking loudly need mobile mechanic {slot_hint}",
            "car won't start dead battery or alternator {urgency_hint}",
            "check engine light blinking diagnostics {slot_hint}",
            "mobile oil change and brake fluid inspection at home",
        ],
    },
}

NEIGHBORHOODS: tuple[dict[str, Any], ...] = (
    {"name": "Downtown Core", "lat": 37.7749, "lon": -122.4194, "density": "dense", "spread": 0.018},
    {"name": "Mission District", "lat": 37.7599, "lon": -122.4148, "density": "dense", "spread": 0.016},
    {"name": "SoMa Tech Hub", "lat": 37.7785, "lon": -122.4056, "density": "dense", "spread": 0.015},
    {"name": "Sunset West", "lat": 37.7535, "lon": -122.4945, "density": "sparse", "spread": 0.032},
    {"name": "North Bay Suburbs", "lat": 37.8420, "lon": -122.4850, "density": "sparse", "spread": 0.040},
    {"name": "East Hills", "lat": 37.7320, "lon": -122.3880, "density": "sparse", "spread": 0.035},
)

NAME_PREFIXES: tuple[str, ...] = (
    "Apex",
    "Metro",
    "Swift",
    "Harbor",
    "BayView",
    "Reliable",
    "Precision",
    "Summit",
    "Evergreen",
    "Urban",
    "Prime",
    "GoldenGate",
    "TrustLine",
    "ProCare",
    "Vertex",
    "BlueWave",
)

NAME_SUFFIXES: dict[str, tuple[str, ...]] = {
    "plumbing": ("Plumbing Co.", "Pipe & Drain", "Hydro Solutions"),
    "electrical": ("Electrical", "VoltWorks", "Circuit Pros"),
    "hvac": ("Climate & HVAC", "AirFlow Tech", "Thermal Systems"),
    "cleaning": ("Clean Team", "Sparkle Services", "PureSpace"),
    "appliance_repair": ("Appliance Care", "FixIt Lab", "HomeTech Repair"),
    "carpentry": ("Woodworks", "Craft & Joinery", "Timber Pros"),
    "landscaping": ("GreenScape", "YardCraft", "TerraCare"),
    "auto_mechanic": ("Mobile Auto", "DriveLine Mechanics", "PitStop Care"),
}


@dataclass
class GeneratedDataset:
    """Container holding the three generated dataset tables."""

    providers: pd.DataFrame
    reviews: pd.DataFrame
    interactions: pd.DataFrame


def _haversine_km_scalar(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return float(2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))


def _compose_review_text(
    rng: np.random.Generator,
    category: str,
    punctuality: float,
    quality: float,
    pricing: float,
    communication: float,
) -> tuple[str, int]:
    """Synthesize nuanced multi-aspect review text with realistic sentiment contrast."""
    clauses: list[str] = []

    if punctuality >= 0.35:
        clauses.append(
            rng.choice([
                "Technician arrived right on time and got straight to work.",
                "Prompt arrival within the promised schedule window.",
                "Quick turnaround and very punctual from start to finish.",
            ])
        )
    elif punctuality <= -0.25:
        clauses.append(
            rng.choice([
                "Showed up over an hour late and left us waiting.",
                "Delayed arrival with no schedule update until I called.",
                "Not punctual at all, missed the morning appointment.",
            ])
        )
    else:
        clauses.append("Arrived slightly after the window, though reasonably quick once here.")

    if quality >= 0.35:
        spec_phrase = rng.choice(CATEGORY_SPECS[category]["specialties"])
        clauses.append(
            rng.choice([
                f"Top-notch workmanship on the {spec_phrase}; thorough and clean diagnosis.",
                f"Very skilled professional who fixed the {spec_phrase} cleanly on the first visit.",
                "Clean, durable repair and left the workspace spotless.",
            ])
        )
    elif quality <= -0.25:
        clauses.append(
            rng.choice([
                "Workmanship felt rushed and the issue came back two days later.",
                "Messy repair and failed to diagnose the root problem properly.",
                "Quality was disappointing; still broken after they left.",
            ])
        )
    else:
        clauses.append("Repair was adequate and works for now, though finish was average.")

    if pricing >= 0.30:
        clauses.append(
            rng.choice([
                "Transparent quote and very fair pricing with no surprise fees.",
                "Great value for the cost compared to other local estimates.",
            ])
        )
    elif pricing <= -0.25:
        clauses.append(
            rng.choice([
                "Way too expensive and overcharged beyond the initial quote.",
                "Steep fee for a brief visit; pricing lacked transparency.",
            ])
        )
    else:
        clauses.append("Pricing was standard for the area, neither cheap nor overpriced.")

    if communication >= 0.35:
        clauses.append(
            rng.choice([
                "Polite, friendly, and clearly explained every repair step.",
                "Responsive communication and courteous attitude throughout.",
            ])
        )
    elif communication <= -0.25:
        clauses.append(
            rng.choice([
                "Communication was poor and staff sounded dismissive when asked questions.",
                "Hard to reach for follow-up and somewhat rude on the phone.",
            ])
        )

    composite = 0.25 * punctuality + 0.35 * quality + 0.20 * pricing + 0.20 * communication
    if composite >= 0.20:
        label = 2
    elif composite <= -0.15:
        label = 0
    else:
        label = 1

    return " ".join(clauses), label


def generate_synthetic_dataset(
    config: PipelineConfig | None = None,
    save_dir: Path | None = None,
) -> GeneratedDataset:
    """Create reproducible providers, reviews, and query-candidate interactions."""
    cfg = config or PipelineConfig()
    rng = np.random.default_rng(cfg.seed)

    # 1. Generate Providers
    provider_rows: list[dict[str, Any]] = []
    latent_provider_state: dict[str, dict[str, float]] = {}

    for idx in range(cfg.n_providers):
        pid = f"P{idx:04d}"
        cat = SERVICE_CATEGORIES[idx % len(SERVICE_CATEGORIES)]
        spec_list = CATEGORY_SPECS[cat]["specialties"]
        chosen_specs = rng.choice(spec_list, size=3, replace=False)

        hood = NEIGHBORHOODS[int(rng.integers(0, len(NEIGHBORHOODS)))]
        # Dense neighborhoods get slightly higher probability
        if rng.random() < 0.62:
            hood = NEIGHBORHOODS[int(rng.integers(0, 3))]

        lat = float(hood["lat"] + rng.normal(0.0, hood["spread"]))
        lon = float(hood["lon"] + rng.normal(0.0, hood["spread"]))

        rate_lo, rate_hi = CATEGORY_SPECS[cat]["rate_range"]
        hourly_rate = float(np.round(rng.uniform(rate_lo, rate_hi), 2))

        # Latent traits (never saved directly to CSV)
        true_quality = float(np.clip(rng.normal(3.95, 0.62), 2.1, 4.98))
        true_punctuality = float(np.clip((true_quality - 3.7) * 0.65 + rng.normal(0.0, 0.35), -1.0, 1.0))
        true_pricing_fair = float(np.clip(-0.4 * ((hourly_rate - rate_lo) / (rate_hi - rate_lo) - 0.5) + rng.normal(0.1, 0.35), -1.0, 1.0))
        true_comm = float(np.clip((true_quality - 3.8) * 0.5 + rng.normal(0.05, 0.35), -1.0, 1.0))

        # 18% cold-start providers (0..3 reviews), rest 8..65 reviews
        is_cold_start = rng.random() < 0.18
        n_reviews = int(rng.integers(0, 4)) if is_cold_start else int(rng.integers(8, 55))

        n_slots = int(rng.integers(2, len(TIME_SLOTS) + 1))
        slots = sorted(rng.choice(TIME_SLOTS, size=n_slots, replace=False).tolist())
        availability_score = float(np.round(np.clip(rng.beta(2.8, 1.8), 0.05, 0.99), 3))

        is_verified = int(rng.random() < (0.55 if is_cold_start else 0.84))
        resp_time = float(np.round(np.clip(rng.gamma(3.0, 12.0), 5.0, 180.0), 1))
        if rng.random() < 0.08:
            resp_time = np.nan  # Realistic missingness for newly onboarded/untracked providers

        years_exp = float(int(rng.integers(1, 22)))
        if rng.random() < 0.05:
            years_exp = np.nan

        name = f"{rng.choice(NAME_PREFIXES)} {rng.choice(NAME_SUFFIXES[cat])}"
        description = (
            f"{name} offers licensed {cat.replace('_', ' ')} services in {hood['name']}. "
            f"Specializing in {', '.join(chosen_specs)} with {'24/7 emergency dispatch' if 'emergency_24_7' in slots else 'scheduled appointments'}."
        )

        provider_rows.append(
            {
                "provider_id": pid,
                "business_name": name,
                "category": cat,
                "sub_specialties": "|".join(chosen_specs),
                "description": description,
                "neighborhood": hood["name"],
                "geo_density": hood["density"],
                "latitude": round(lat, 6),
                "longitude": round(lon, 6),
                "hourly_rate": hourly_rate,
                "availability_score": availability_score,
                "available_slots": "|".join(slots),
                "response_time_mins": resp_time,
                "years_experience": years_exp,
                "is_verified": is_verified,
                "is_cold_start_true": int(is_cold_start),
            }
        )
        latent_provider_state[pid] = {
            "true_quality": true_quality,
            "true_punctuality": true_punctuality,
            "true_quality_sent": float(np.clip((true_quality - 3.6) * 0.75, -1.0, 1.0)),
            "true_pricing_fair": true_pricing_fair,
            "true_comm": true_comm,
            "n_reviews": n_reviews,
        }

    providers_df = pd.DataFrame(provider_rows)

    # 2. Generate Reviews
    review_rows: list[dict[str, Any]] = []
    rev_counter = 0
    for row in provider_rows:
        pid = row["provider_id"]
        cat = row["category"]
        state = latent_provider_state[pid]
        n_rev = int(state["n_reviews"])
        for _ in range(n_rev):
            p_s = float(np.clip(state["true_punctuality"] + rng.normal(0.0, 0.28), -1.0, 1.0))
            q_s = float(np.clip(state["true_quality_sent"] + rng.normal(0.0, 0.25), -1.0, 1.0))
            pr_s = float(np.clip(state["true_pricing_fair"] + rng.normal(0.0, 0.28), -1.0, 1.0))
            c_s = float(np.clip(state["true_comm"] + rng.normal(0.0, 0.28), -1.0, 1.0))

            text, label = _compose_review_text(rng, cat, p_s, q_s, pr_s, c_s)
            star_raw = state["true_quality"] + 0.55 * (q_s - state["true_quality_sent"]) + rng.normal(0.0, 0.45)
            user_rating = int(np.clip(np.round(star_raw), 1, 5))
            days_ago = int(rng.integers(1, 540))
            review_rows.append(
                {
                    "review_id": f"R{rev_counter:06d}",
                    "provider_id": pid,
                    "user_rating": user_rating,
                    "review_text": text,
                    "days_ago": days_ago,
                    "verified_booking": int(rng.random() < 0.85),
                    "helpful_votes": int(rng.poisson(1.4)),
                    "sentiment_label": label,
                }
            )
            rev_counter += 1

    reviews_df = pd.DataFrame(review_rows)

    # Add observed raw rating summary to providers (purely observational, with NaN if 0 reviews)
    rev_agg = (
        reviews_df.groupby("provider_id")
        .agg(observed_avg_rating=("user_rating", "mean"), review_count=("review_id", "count"))
        .reset_index()
    )
    providers_df = providers_df.merge(rev_agg, on="provider_id", how="left")
    providers_df["review_count"] = providers_df["review_count"].fillna(0).astype(int)
    providers_df["observed_avg_rating"] = providers_df["observed_avg_rating"].round(3)

    # 3. Generate Search Queries & Candidate Pools with Non-Linear Latent Utility
    interaction_rows: list[dict[str, Any]] = []
    providers_by_cat = {
        c: providers_df.index[providers_df["category"] == c].to_numpy()
        for c in SERVICE_CATEGORIES
    }
    all_indices = np.arange(len(providers_df))

    for q_idx in range(cfg.n_queries):
        qid = f"Q{q_idx:04d}"
        user_id = f"U{int(rng.integers(0, 260)):04d}"
        target_cat = SERVICE_CATEGORIES[int(rng.integers(0, len(SERVICE_CATEGORIES)))]
        is_urgent = int(rng.random() < 0.30)
        requested_slot = "emergency_24_7" if is_urgent else str(rng.choice(TIME_SLOTS[:-1]))

        hood = NEIGHBORHOODS[int(rng.integers(0, len(NEIGHBORHOODS)))]
        user_lat = float(hood["lat"] + rng.normal(0.0, hood["spread"] * 0.85))
        user_lon = float(hood["lon"] + rng.normal(0.0, hood["spread"] * 0.85))

        rate_lo, rate_hi = CATEGORY_SPECS[target_cat]["rate_range"]
        max_budget = float(np.round(rng.uniform(rate_lo * 1.05, rate_hi * 1.15), 2))

        slot_hint = "tonight ASAP" if is_urgent else f"this {requested_slot.replace('_', ' ')}"
        urgency_hint = "urgent emergency" if is_urgent else "same week"
        template = str(rng.choice(CATEGORY_SPECS[target_cat]["query_templates"]))
        query_text = template.format(slot_hint=slot_hint, urgency_hint=urgency_hint)

        # Build realistic candidate pool: ~13 same-category, ~6 adjacent-category, ~6 random distractors
        same_pool = providers_by_cat[target_cat]
        adj_cats = CATEGORY_SPECS[target_cat]["adjacent"]
        adj_pool = np.concatenate([providers_by_cat[ac] for ac in adj_cats])

        n_same = min(13, len(same_pool))
        n_adj = min(6, len(adj_pool))
        chosen_same = rng.choice(same_pool, size=n_same, replace=False)
        chosen_adj = rng.choice(adj_pool, size=n_adj, replace=False)
        used = set(chosen_same.tolist()) | set(chosen_adj.tolist())
        remaining = np.array([i for i in all_indices if i not in used])
        n_rand = max(0, cfg.candidates_per_query - len(used))
        chosen_rand = rng.choice(remaining, size=n_rand, replace=False)
        cand_indices = np.concatenate([chosen_same, chosen_adj, chosen_rand])
        rng.shuffle(cand_indices)

        # Compute non-linear latent utility for candidates in this query
        utilities: list[float] = []
        dists: list[float] = []
        for p_idx in cand_indices:
            prow = providers_df.iloc[p_idx]
            pid = prow["provider_id"]
            st = latent_provider_state[pid]

            dist_km = _haversine_km_scalar(user_lat, user_lon, prow["latitude"], prow["longitude"])
            dists.append(dist_km)

            if prow["category"] == target_cat:
                cat_match = 1.0
            elif prow["category"] in adj_cats:
                cat_match = 0.25
            else:
                cat_match = 0.0

            slot_match = 1.0 if requested_slot in str(prow["available_slots"]).split("|") else 0.0
            spatial_decay = float(np.exp(-dist_km / (5.0 if is_urgent else 8.5)))
            budget_ratio = prow["hourly_rate"] / max_budget
            price_utility = 1.0 - max(0.0, budget_ratio - 1.0) * 1.8

            quality_norm = (st["true_quality"] - 2.0) / 3.0
            aspect_utility = (
                (0.45 if is_urgent else 0.22) * st["true_punctuality"]
                + 0.40 * st["true_quality_sent"]
                + 0.22 * st["true_pricing_fair"]
                + 0.16 * st["true_comm"]
            )
            avail_term = prow["availability_score"] * (0.45 + 0.55 * slot_match)
            resp_val = 45.0 if pd.isna(prow["response_time_mins"]) else float(prow["response_time_mins"])
            resp_term = float(np.exp(-resp_val / 45.0))

            # Non-linear gating: wrong category caps utility sharply
            raw_util = (
                cat_match
                * (
                    0.30 * quality_norm
                    + 0.24 * spatial_decay
                    + 0.18 * avail_term
                    + 0.14 * np.clip(price_utility, 0.0, 1.2)
                    + 0.12 * aspect_utility
                    + 0.08 * resp_term
                    + 0.06 * prow["is_verified"]
                )
                + (0.10 * spatial_decay if cat_match > 0 else 0.0)
                + rng.normal(0.0, 0.055)
            )
            utilities.append(float(raw_util))

        # Convert relative within-query utility into graded relevance 0, 1, 2, 3
        u_arr = np.array(utilities)
        for rank_idx, p_idx in enumerate(cand_indices):
            prow = providers_df.iloc[p_idx]
            u_val = float(u_arr[rank_idx])
            if prow["category"] != target_cat:
                grade = 1 if (prow["category"] in adj_cats and u_val > np.quantile(u_arr, 0.65)) else 0
            else:
                if u_val >= np.quantile(u_arr, 0.84):
                    grade = 3
                elif u_val >= np.quantile(u_arr, 0.62):
                    grade = 2
                elif u_val >= np.quantile(u_arr, 0.35):
                    grade = 1
                else:
                    grade = 0

            interaction_rows.append(
                {
                    "query_id": qid,
                    "user_id": user_id,
                    "query_text": query_text,
                    "target_category": target_cat,
                    "user_lat": round(user_lat, 6),
                    "user_lon": round(user_lon, 6),
                    "requested_slot": requested_slot,
                    "is_urgent": is_urgent,
                    "max_budget": max_budget,
                    "geo_density_slice": hood["density"],
                    "provider_id": prow["provider_id"],
                    "relevance_grade": grade,
                }
            )

    interactions_df = pd.DataFrame(interaction_rows)

    # Drop purely latent column from public providers table before persisting
    providers_clean = providers_df.drop(columns=["is_cold_start_true"]).copy()

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        providers_clean.to_csv(save_dir / "providers.csv", index=False)
        reviews_df.to_csv(save_dir / "reviews.csv", index=False)
        interactions_df.to_csv(save_dir / "interactions.csv", index=False)

    return GeneratedDataset(
        providers=providers_clean,
        reviews=reviews_df,
        interactions=interactions_df,
    )


def load_or_generate_dataset(
    data_dir: Path = DATA_DIR,
    config: PipelineConfig | None = None,
    force_regenerate: bool = False,
) -> GeneratedDataset:
    """Load persisted CSV tables or generate them deterministically if absent."""
    p_path = data_dir / "providers.csv"
    r_path = data_dir / "reviews.csv"
    i_path = data_dir / "interactions.csv"

    if not force_regenerate and p_path.exists() and r_path.exists() and i_path.exists():
        return GeneratedDataset(
            providers=pd.read_csv(p_path),
            reviews=pd.read_csv(r_path),
            interactions=pd.read_csv(i_path),
        )
    return generate_synthetic_dataset(config=config, save_dir=data_dir)
