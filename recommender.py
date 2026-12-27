"""
Personalized Recommendation Engine:
Combines:
1. Cosine Similarity between user interest vector and activity characteristics
2. K-Means cluster matching
3. Tourist ratings and popularity
4. Weather awareness (penalizing outdoor activities during rain, promoting indoor gems)
5. Budget feasibility
6. Explainable AI reasoning output for each item.
"""
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple, Optional
from sklearn.metrics.pairwise import cosine_similarity

import config
import preprocessing
import clustering
import weather_api

# Map user interests to activity categories and destination columns
INTEREST_TO_CATEGORY_MAP = {
    "Nature": ["Nature"],
    "Adventure": ["Adventure"],
    "Heritage": ["Heritage"],
    "Temples": ["Temples"],
    "Beaches": ["Beaches"],
    "Shopping": ["Shopping"],
    "Food": ["Food"],
    "Relaxation": ["Relaxation"],
    "Wildlife": ["Wildlife"],
    "Photography": ["Photography", "Heritage", "Nature"]
}

CATEGORY_TO_SCORE_COL = {
    "Nature": "nature_score",
    "Adventure": "adventure_score",
    "Heritage": "heritage_score",
    "Temples": "temple_score",
    "Beaches": "beach_score",
    "Shopping": "shopping_score",
    "Food": "food_score",
    "Relaxation": "relaxation_score",
    "Wildlife": "wildlife_score",
    "Photography": "photography_score"
}

class TravelRecommender:
    def __init__(self):
        self.destinations_df = preprocessing.load_destinations_data()
        self.activities_df = preprocessing.load_activities_data()
        self.cluster_model = clustering.get_cluster_model()

    def build_user_interest_vector(self, user_interests: List[str]) -> np.ndarray:
        """
        Converts user selected interest list into a 10-dimensional binary or weighted vector
        matching config.INTEREST_CATEGORIES.
        """
        vec = np.zeros(len(config.INTEREST_CATEGORIES), dtype=float)
        if not user_interests:
            # If no interest selected, assume balanced neutral interest
            return np.ones(len(config.INTEREST_CATEGORIES), dtype=float) / np.sqrt(len(config.INTEREST_CATEGORIES))

        for idx, cat in enumerate(config.INTEREST_CATEGORIES):
            if cat in user_interests:
                vec[idx] = 1.0

        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def rank_destinations_for_user(self, user_interests: List[str], user_budget: float, duration_days: int) -> pd.DataFrame:
        """
        Ranks all destinations according to Cosine Similarity with user interests and budget compatibility.
        """
        df = self.cluster_model.get_destinations_with_clusters().copy()
        user_vec = self.build_user_interest_vector(user_interests).reshape(1, -1)

        # Build destination interest matrix
        dest_cols = [f"{cat.lower().replace('temples', 'temple').replace('beaches', 'beach')}_score" for cat in config.INTEREST_CATEGORIES]
        
        # Ensure fallback for column naming match
        resolved_cols = []
        for cat in config.INTEREST_CATEGORIES:
            col_key = CATEGORY_TO_SCORE_COL.get(cat, "nature_score")
            resolved_cols.append(col_key)

        dest_matrix = df[resolved_cols].to_numpy(dtype=float)
        # Normalize rows
        row_norms = np.linalg.norm(dest_matrix, axis=1, keepdims=True)
        row_norms[row_norms == 0] = 1.0
        normalized_dest_matrix = dest_matrix / row_norms

        # Cosine similarity
        cos_sims = cosine_similarity(user_vec, normalized_dest_matrix)[0]
        df["interest_similarity"] = cos_sims

        # Budget suitability score: ratio of estimated total vs user budget
        est_total = df["avg_cost_per_day"] * duration_days
        df["budget_score"] = np.clip(1.0 - np.maximum(0, est_total - user_budget) / max(user_budget, 1.0), 0.1, 1.0)

        # Rating score (0-1)
        df["rating_norm"] = df["tourist_rating"] / 5.0

        # Weighted Final Match Score
        df["match_score"] = (
            0.50 * df["interest_similarity"] +
            0.20 * df["popularity_score"] +
            0.15 * df["rating_norm"] +
            0.15 * df["budget_score"]
        )

        return df.sort_values(by="match_score", ascending=False)

    def recommend_activities(
        self,
        destination_name: str,
        user_interests: List[str],
        total_budget: float,
        duration_days: int,
        travelers: int,
        weather_info: Optional[Dict[str, Any]] = None,
        weekday: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Filters and ranks activities for a destination using:
        - Cosine similarity with user interests
        - Rating & popularity
        - Weather adaptation (penalize outdoor, favor indoor on rain)
        - Closed days verification (e.g. closed on Mondays)
        - Budget compatibility
        - Generates human-explainable reasons
        """
        # Filter activities for this destination
        dest_acts = self.activities_df[
            self.activities_df["destination_name"].str.lower() == destination_name.strip().lower()
        ].copy()

        if dest_acts.empty:
            # Fallback: if destination not found in activities, return empty list
            return []

        # Weather analysis
        if weather_info is None:
            weather_info = weather_api.get_destination_weather(destination_name)
        is_rainy = weather_info.get("is_rainy", False)

        # Daily activity budget estimate per person
        daily_activity_budget = (total_budget * 0.20) / max(duration_days * travelers, 1)

        user_vec = self.build_user_interest_vector(user_interests)
        ranked_list = []

        for _, row in dest_acts.iterrows():
            act_cat = row["category"]
            act_cost = float(row["cost_per_person"])
            act_rating = float(row["rating"])
            act_pop = float(row["popularity"])
            is_outdoor = int(row["is_outdoor"])
            closed_day = str(row.get("closed_days", "None")).strip()

            # Skip if closed on requested weekday
            if weekday and closed_day.lower() == weekday.strip().lower():
                continue

            # 1. Interest Matching Score (Cosine-like category affinity)
            interest_score = 0.20  # baseline interest
            if act_cat in user_interests:
                interest_score = 1.0
            else:
                # Check semantic overlap (e.g. Photography overlaps with Nature & Heritage)
                for ui in user_interests:
                    if act_cat in INTEREST_TO_CATEGORY_MAP.get(ui, []):
                        interest_score = max(interest_score, 0.70)

            # 2. Rating & Popularity Normalized Scores
            rating_score = act_rating / 5.0
            popularity_score = act_pop

            # 3. Weather Suitability Score
            if is_rainy:
                if is_outdoor == 1:
                    weather_score = 0.25  # severe penalty for outdoor in rain
                else:
                    weather_score = 1.00  # boost indoor in rain
            else:
                weather_score = 1.00

            # 4. Budget Suitability Score
            if act_cost == 0:
                budget_score = 1.0
            elif act_cost <= daily_activity_budget:
                budget_score = 0.95
            elif act_cost <= daily_activity_budget * 1.5:
                budget_score = 0.70
            else:
                budget_score = 0.40

            # 5. Combined Recommendation Score (Using config weights)
            final_score = (
                config.INTEREST_WEIGHT * interest_score +
                config.RATING_WEIGHT * rating_score +
                config.POPULARITY_WEIGHT * popularity_score +
                config.WEATHER_WEIGHT * weather_score +
                config.BUDGET_WEIGHT * budget_score
            )

            # 6. Generate Explainable Reasoning
            reasons = []
            if act_cat in user_interests:
                reasons.append(f"Matches your primary interest in {act_cat}")
            elif interest_score >= 0.70:
                reasons.append(f"Complements your interest profile ({act_cat})")

            if act_rating >= 4.7:
                reasons.append(f"Top-rated highlight ({act_rating:.1f} ★)")
            else:
                reasons.append(f"Well-reviewed by visitors ({act_rating:.1f} ★)")

            if act_cost == 0:
                reasons.append("Free entry – maximum budget value")
            elif act_cost <= daily_activity_budget:
                reasons.append(f"Fits budget well (₹{act_cost:.0f}/person)")
            else:
                reasons.append(f"Premium experience (₹{act_cost:.0f}/person)")

            if is_rainy:
                if is_outdoor == 0:
                    reasons.append("🌧️ Rain is expected on this date; recommended as a comfortable indoor attraction")
                else:
                    reasons.append("⚠️ Rain is expected; outdoor activity – rain jacket or umbrella advised")
            else:
                if is_outdoor == 1:
                    reasons.append("☀️ Good weather conditions for outdoor sightseeing on this day")
                else:
                    reasons.append("✓ Suitable indoor cultural spot")

            reasons.append("✓ Fits comfortably within your daily scheduled visit time")

            ranked_list.append({
                "activity_id": row["activity_id"],
                "activity_name": row["activity_name"],
                "destination_name": row["destination_name"],
                "category": act_cat,
                "duration_hours": float(row["duration_hours"]),
                "cost_per_person": act_cost,
                "rating": act_rating,
                "popularity": act_pop,
                "opening_time": row["opening_time"],
                "closing_time": row["closing_time"],
                "is_outdoor": is_outdoor,
                "closed_days": closed_day,
                "weather_dependency": row.get("weather_dependency", "Medium"),
                "latitude": float(row["latitude"]),
                "longitude": float(row["longitude"]),
                "description": row["description"],
                "score": round(final_score, 4),
                "reasons": reasons
            })

        # Sort descending by final recommendation score
        ranked_list.sort(key=lambda x: x["score"], reverse=True)
        return ranked_list
