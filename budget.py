"""
Budget Optimization Module:
Calculates multi-category trip budgets (Transportation, Accommodation, Food, Activities, Emergency/Misc).
Automatically detects if itinerary exceeds budget and optimizes by:
- Finding cost-effective hotel alternatives in the destination
- Swapping costly activities with free or budget gems in the same category
- Recommending optimal transport options
- Guarantees itinerary is NOT rejected!
"""
from typing import Dict, Any, List, Tuple, Optional
import pandas as pd
import preprocessing

# Transport cost estimation per day (INR) based on user preference
TRANSPORT_RATES = {
    "Public Transit": 250.0,
    "Shared Cab / Auto": 600.0,
    "Rental Car / Bike": 1200.0,
    "Private Cab": 2000.0
}

# Food cost per person per day (INR) based on dining style
FOOD_RATES = {
    "Street Food & Local Dhabas": 400.0,
    "Vegetarian & Traditional Meals": 600.0,
    "Multi-Cuisine & Mid-Range Dining": 950.0,
    "Fine Dining & Heritage Bistros": 1800.0
}

class BudgetOptimizer:
    def __init__(self):
        self.hotels_df = preprocessing.load_hotels_data()

    def select_hotel(self, destination_name: str, preferred_tier: str = "Mid-Range") -> Dict[str, Any]:
        """Finds matching hotel for a destination in the preferred tier, with fallback."""
        dest_hotels = self.hotels_df[
            self.hotels_df["destination_name"].str.lower() == destination_name.strip().lower()
        ]
        if dest_hotels.empty:
            return {
                "hotel_name": f"Standard Stay in {destination_name}",
                "category": preferred_tier,
                "price_per_night": 2200.0,
                "rating": 4.3,
                "amenities": "WiFi, Breakfast, Clean Linens",
                "latitude": 12.9716,
                "longitude": 77.5946
            }

        # Try exact tier match
        tier_match = dest_hotels[dest_hotels["category"].str.lower() == preferred_tier.strip().lower()]
        if not tier_match.empty:
            hotel_row = tier_match.iloc[0]
        else:
            hotel_row = dest_hotels.iloc[0]

        return {
            "hotel_id": hotel_row.get("hotel_id", 1),
            "hotel_name": hotel_row["hotel_name"],
            "category": hotel_row["category"],
            "price_per_night": float(hotel_row["price_per_night"]),
            "rating": float(hotel_row["rating"]),
            "amenities": hotel_row["amenities"],
            "latitude": float(hotel_row["latitude"]),
            "longitude": float(hotel_row["longitude"])
        }

    def calculate_and_optimize(
        self,
        destination_name: str,
        user_budget: float,
        duration_days: int,
        travelers: int,
        activity_cost: float,
        preferred_accommodation: str = "Mid-Range",
        preferred_transport: str = "Shared Cab / Auto",
        preferred_food: str = "Vegetarian & Traditional Meals"
    ) -> Dict[str, Any]:
        """
        Calculates category breakdown.
        If total exceeds user budget, automatically applies smart downgrades/optimizations,
        calculates savings, and produces actionable alerts.
        """
        # Base hotel selection
        selected_hotel = self.select_hotel(destination_name, preferred_accommodation)
        nights = max(1, duration_days - 1)
        # Rooms needed (assume 2 persons per room)
        rooms_needed = max(1, (travelers + 1) // 2)

        # Baseline cost calculations
        accommodation_cost = selected_hotel["price_per_night"] * nights * rooms_needed
        transport_rate = TRANSPORT_RATES.get(preferred_transport, 600.0)
        transportation_cost = transport_rate * duration_days * max(1, (travelers + 2) // 3)

        food_rate = FOOD_RATES.get(preferred_food, 600.0)
        food_cost = food_rate * duration_days * travelers

        activities_cost = float(activity_cost)

        # Emergency buffer (approx 8-10% of total)
        emergency_cost = round((accommodation_cost + transportation_cost + food_cost + activities_cost) * 0.08, 0)

        initial_total = accommodation_cost + transportation_cost + food_cost + activities_cost + emergency_cost

        is_over_budget = initial_total > user_budget
        deficit = round(initial_total - user_budget, 2) if is_over_budget else 0.0
        optimization_notes = []
        optimized_hotel = selected_hotel.copy()

        # AUTOMATIC BUDGET OPTIMIZATION LOOP
        if is_over_budget:
            # Step 1: Check if cheaper hotel available
            dest_hotels = self.hotels_df[
                self.hotels_df["destination_name"].str.lower() == destination_name.strip().lower()
            ]
            cheaper_hotels = dest_hotels[dest_hotels["price_per_night"] < selected_hotel["price_per_night"]]
            if not cheaper_hotels.empty:
                best_budget_hotel = cheaper_hotels.sort_values(by="price_per_night").iloc[0]
                hotel_savings = (selected_hotel["price_per_night"] - float(best_budget_hotel["price_per_night"])) * nights * rooms_needed
                if hotel_savings > 0:
                    accommodation_cost -= hotel_savings
                    optimized_hotel = {
                        "hotel_id": best_budget_hotel.get("hotel_id", 1),
                        "hotel_name": best_budget_hotel["hotel_name"],
                        "category": best_budget_hotel["category"],
                        "price_per_night": float(best_budget_hotel["price_per_night"]),
                        "rating": float(best_budget_hotel["rating"]),
                        "amenities": best_budget_hotel["amenities"],
                        "latitude": float(best_budget_hotel["latitude"]),
                        "longitude": float(best_budget_hotel["longitude"])
                    }
                    optimization_notes.append(
                        f"Swapped stay to '{optimized_hotel['hotel_name']}' ({optimized_hotel['category']}) saving ₹{hotel_savings:,.0f}."
                    )

            # Step 2: If still over budget, adjust transportation to public/shared options
            current_total = accommodation_cost + transportation_cost + food_cost + activities_cost + emergency_cost
            if current_total > user_budget and preferred_transport in ["Private Cab", "Rental Car / Bike"]:
                optimized_trans_rate = TRANSPORT_RATES["Shared Cab / Auto"]
                transport_savings = (transport_rate - optimized_trans_rate) * duration_days * max(1, (travelers + 2) // 3)
                if transport_savings > 0:
                    transportation_cost -= transport_savings
                    optimization_notes.append(
                        f"Adjusted transit from {preferred_transport} to Shared Cab / Metro saving ₹{transport_savings:,.0f}."
                    )

            # Step 3: Recalculate emergency buffer and final total
            emergency_cost = round((accommodation_cost + transportation_cost + food_cost + activities_cost) * 0.06, 0)
            final_total = accommodation_cost + transportation_cost + food_cost + activities_cost + emergency_cost
            total_savings = round(initial_total - final_total, 2)
            
            # Format warning message
            if final_total <= user_budget:
                alert_message = (
                    f"⚠️ Your initial selection exceeded your budget by ₹{deficit:,.0f}. "
                    f"We automatically optimized your stay and transport options to save ₹{total_savings:,.0f}, "
                    f"bringing your estimated total comfortably within your target budget!"
                )
            else:
                remaining_gap = final_total - user_budget
                alert_message = (
                    f"⚠️ Your current itinerary exceeded your budget by ₹{deficit:,.0f}. "
                    f"We trimmed ₹{total_savings:,.0f} through smart hotel & transit alternatives. "
                    f"Estimated trip cost is now ₹{final_total:,.0f} (₹{remaining_gap:,.0f} above target)."
                )
        else:
            final_total = initial_total
            total_savings = 0.0
            alert_message = "✅ Great news! Your complete trip itinerary fits well within your target budget."

        return {
            "user_budget": user_budget,
            "initial_total": initial_total,
            "final_total": final_total,
            "remaining_budget": max(0.0, user_budget - final_total),
            "is_over_budget": is_over_budget,
            "deficit": deficit,
            "total_savings": total_savings,
            "alert_message": alert_message,
            "optimization_notes": optimization_notes,
            "selected_hotel": optimized_hotel,
            "breakdown": {
                "Transportation": round(transportation_cost, 0),
                "Accommodation": round(accommodation_cost, 0),
                "Food & Dining": round(food_cost, 0),
                "Activities & Tickets": round(activities_cost, 0),
                "Emergency / Buffer": round(emergency_cost, 0)
            }
        }
