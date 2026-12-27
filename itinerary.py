
"""
Time-Aware & Date-Aware Itinerary Generation Module.

Features:
- Calendar-aware day-by-day itinerary scheduling
- Opening-hours and closed-day checks
- Weather-aware indoor/outdoor recommendations
- Travel-time estimates between attractions
- Dedicated meal breaks
- Intercity distance and driving-time estimates
- Safe handling of unknown activity prices
"""

import math
import datetime
from datetime import timedelta
from typing import List, Dict, Any, Optional, Union

import config


# ---------------------------------------------------------
# DISTANCE AND TRAVEL TIME HELPERS
# ---------------------------------------------------------

def haversine_distance_km(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
) -> float:
    """Calculate approximate straight-line distance in kilometres."""

    try:
        lat1, lon1, lat2, lon2 = map(
            float, (lat1, lon1, lat2, lon2)
        )
    except (TypeError, ValueError):
        return 0.0

    if (
        not all(math.isfinite(v) for v in (lat1, lon1, lat2, lon2))
        or (lat1 == 0 and lon1 == 0)
        or (lat2 == 0 and lon2 == 0)
    ):
        return 0.0

    earth_radius_km = 6371.0

    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)

    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlon / 2) ** 2
    )

    a = max(0.0, min(1.0, a))
    return earth_radius_km * 2 * math.atan2(
        math.sqrt(a), math.sqrt(1 - a)
    )


def estimate_travel_time_minutes(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
) -> int:
    """
    Estimate local travel time using straight-line distance.

    This is a rough estimate, not a live road-navigation result.
    """

    distance = haversine_distance_km(lat1, lon1, lat2, lon2)

    if distance <= 0:
        return 15

    minutes = int((distance / 25.0) * 60.0) + 10
    return max(15, min(minutes, 90))


def estimate_intercity_travel(
    origin_name: str,
    origin_coords: Optional[Dict[str, float]],
    dest_name: str,
    dest_coords: Optional[Dict[str, float]],
) -> Dict[str, Any]:
    """
    Estimate intercity driving distance and duration.

    IMPORTANT:
    This uses straight-line distance and a road-winding multiplier.
    It is not a verified route or live traffic calculation.
    """

    if not origin_coords or not dest_coords:
        return {
            "origin": origin_name,
            "destination": dest_name,
            "distance_km": None,
            "duration_hours": None,
            "duration_text": "Unavailable",
            "journey_text": (
                f"Travel from {origin_name} to {dest_name}. "
                "Journey estimate unavailable because coordinates "
                "are missing."
            ),
            "transport_mode": "Driving",
            "is_estimate": True,
            "fare": None,
        }

    try:
        o_lat = float(origin_coords["latitude"])
        o_lon = float(origin_coords["longitude"])
        d_lat = float(dest_coords["latitude"])
        d_lon = float(dest_coords["longitude"])
    except (KeyError, TypeError, ValueError):
        return {
            "origin": origin_name,
            "destination": dest_name,
            "distance_km": None,
            "duration_hours": None,
            "duration_text": "Unavailable",
            "journey_text": (
                f"Travel from {origin_name} to {dest_name}. "
                "Journey estimate unavailable."
            ),
            "transport_mode": "Driving",
            "is_estimate": True,
            "fare": None,
        }

    straight_distance = haversine_distance_km(
        o_lat, o_lon, d_lat, d_lon
    )

    if straight_distance <= 0:
        return {
            "origin": origin_name,
            "destination": dest_name,
            "distance_km": None,
            "duration_hours": None,
            "duration_text": "Unavailable",
            "journey_text": (
                f"Travel from {origin_name} to {dest_name}. "
                "A reliable distance estimate is unavailable."
            ),
            "transport_mode": "Driving",
            "is_estimate": True,
            "fare": None,
        }

    # Approximate road distance; actual roads may differ considerably.
    road_distance = round(straight_distance * 1.28)

    try:
        average_speed = float(
            config.AVERAGE_INTERCITY_SPEED_KMH
        )
        if average_speed <= 0:
            average_speed = 50.0
    except (AttributeError, TypeError, ValueError):
        average_speed = 50.0

    duration_hours = road_distance / average_speed

    total_minutes = round(duration_hours * 60)
    hours, minutes = divmod(total_minutes, 60)

    if hours:
        duration_text = f"{hours}h {minutes}m"
    else:
        duration_text = f"{minutes} mins"

    journey_text = (
        f"Approximate drive: {origin_name} → {dest_name} "
        f"(~{road_distance} km, estimated {duration_text})"
    )

    return {
        "origin": origin_name,
        "destination": dest_name,
        "distance_km": road_distance,
        "duration_hours": round(duration_hours, 1),
        "duration_text": duration_text,
        "journey_text": journey_text,
        "transport_mode": "Driving",
        "is_estimate": True,
        "fare": None,
    }


# ---------------------------------------------------------
# GENERAL HELPERS
# ---------------------------------------------------------

def parse_time_str(time_str: Any) -> datetime.datetime:
    """Parse a time string in HH:MM format."""

    try:
        return datetime.datetime.strptime(
            str(time_str).strip(), "%H:%M"
        )
    except (TypeError, ValueError):
        return datetime.datetime.strptime("09:00", "%H:%M")


def format_time_12h(dt: datetime.datetime) -> str:
    """Format time as 12-hour clock."""

    return dt.strftime("%I:%M %p").lstrip("0")


def format_time_24h(dt: datetime.datetime) -> str:
    """Format time as 24-hour clock."""

    return dt.strftime("%H:%M")


def _valid_number(value: Any) -> Optional[float]:
    """Convert a value to a finite float, or return None."""

    if value is None:
        return None

    try:
        number = float(value)
    except (TypeError, ValueError):
        return None

    if not math.isfinite(number):
        return None

    return number


def _activity_price(candidate: Dict[str, Any]) -> Optional[float]:
    """
    Return the supplied per-person activity price.

    Missing/invalid prices remain unknown. Explicit zero is preserved,
    but this function cannot independently verify free entry.
    """

    price = _valid_number(candidate.get("cost_per_person"))

    if price is None or price < 0:
        return None

    return price


def _get_score(candidate: Dict[str, Any]) -> float:
    """Safely retrieve an activity recommendation score."""

    return _valid_number(candidate.get("score")) or 0.0


def _get_coordinate(
    item: Dict[str, Any],
    key: str,
    fallback: float = 0.0,
) -> float:
    """Read a coordinate without raising on missing data."""

    value = _valid_number(item.get(key))
    return value if value is not None else fallback


# ---------------------------------------------------------
# ITINERARY SCHEDULER
# ---------------------------------------------------------

class ItineraryScheduler:
    def __init__(self, pace: str = "Balanced"):
        self.pace = (
            pace if pace in config.PACE_CONFIG else "Balanced"
        )
        self.pace_settings = config.PACE_CONFIG[self.pace]

    def generate_itinerary(
        self,
        candidate_activities: List[Dict[str, Any]],
        start_date: Optional[Union[datetime.date, str]] = None,
        end_date: Optional[Union[datetime.date, str]] = None,
        duration_days: Optional[int] = None,
        travelers: int = 1,
        hotel_coords: Optional[Dict[str, float]] = None,
        weather_data: Optional[Dict[str, Any]] = None,
        origin_name: str = "Bengaluru",
        origin_coords: Optional[Dict[str, float]] = None,
        destination_name: str = "Coorg",
        dest_coords: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """Build a date-aware itinerary and track unknown activity costs."""

        today = datetime.date.today()

        # Resolve start date.
        if isinstance(start_date, datetime.datetime):
            start_date = start_date.date()
        elif isinstance(start_date, str):
            try:
                start_date = datetime.datetime.strptime(
                    start_date, "%Y-%m-%d"
                ).date()
            except ValueError:
                start_date = today
        elif not isinstance(start_date, datetime.date):
            start_date = today

        # Resolve end date.
        if isinstance(end_date, datetime.datetime):
            end_date = end_date.date()
        elif isinstance(end_date, str):
            try:
                end_date = datetime.datetime.strptime(
                    end_date, "%Y-%m-%d"
                ).date()
            except ValueError:
                end_date = None

        if end_date is None:
            days = max(1, duration_days or 3)
            end_date = start_date + timedelta(days=days - 1)

        if end_date < start_date:
            raise ValueError(
                "End date must be on or after the start date."
            )

        date_list = []
        current_date = start_date

        while current_date <= end_date:
            date_list.append(current_date)
            current_date += timedelta(days=1)

        effective_days = len(date_list)
        travelers = max(1, int(travelers or 1))

        max_daily_acts = max(
            1, int(self.pace_settings["max_activities"])
        )
        duration_mult = float(
            self.pace_settings["duration_multiplier"]
        )
        lunch_duration_hours = float(
            self.pace_settings["lunch_duration_hours"]
        )

        journey_info = estimate_intercity_travel(
            origin_name,
            origin_coords,
            destination_name,
            dest_coords,
        )

        remaining_pool = list(candidate_activities or [])

        # Determine starting location.
        if hotel_coords:
            current_lat = _get_coordinate(hotel_coords, "latitude")
            current_lon = _get_coordinate(hotel_coords, "longitude")
        elif remaining_pool:
            current_lat = _get_coordinate(
                remaining_pool[0], "latitude"
            )
            current_lon = _get_coordinate(
                remaining_pool[0], "longitude"
            )
        else:
            current_lat, current_lon = 0.0, 0.0

        daily_weather_dict = {}
        if weather_data:
            daily_weather_dict = (
                weather_data.get("daily_forecasts", {}) or {}
            )

        days_schedule = []
        all_scheduled_items = []

        for day_idx, travel_date in enumerate(date_list, start=1):
            day_items = []
            weekday_name = travel_date.strftime("%A")
            formatted_date = travel_date.strftime("%d %B %Y")
            date_key = travel_date.strftime("%Y-%m-%d")

            # Weather for this calendar date.
            day_weather = daily_weather_dict.get(date_key, {}) or {}

            day_temp = day_weather.get("temperature_c")
            day_rain_prob = day_weather.get("rain_probability_pct")
            day_condition = day_weather.get(
                "condition", "Forecast unavailable"
            )
            day_icon = day_weather.get("icon", "🌤️")

            rain_probability = _valid_number(day_rain_prob)
            rainy_flag = day_weather.get("is_rainy", False)

            # Treat probability >= 50% as a practical rainy-day threshold.
            is_rainy_day = bool(rainy_flag) or (
                rain_probability is not None
                and rain_probability >= 50
            )

            weather_adaptation_message = ""
            if is_rainy_day:
                weather_adaptation_message = (
                    "Rain may affect outdoor plans. Indoor attractions "
                    "are prioritised where suitable alternatives exist."
                )

            day_header = (
                f"🌿 Day {day_idx} — {weekday_name}, {formatted_date}"
            )

            current_time = parse_time_str(
                self.pace_settings["start_time"]
            )
            day_end_limit = parse_time_str(
                self.pace_settings["end_time"]
            )

            # Morning departure is a schedule marker, not a transport fare.
            departure_end = current_time + timedelta(minutes=15)

            day_items.append({
                "type": "logistics",
                "start_time": format_time_12h(current_time),
                "end_time": format_time_12h(departure_end),
                "activity_name": "Depart from Accommodation",
                "category": "Logistics",
                "duration_hours": 0.25,
                "travel_time_mins": 0,
                "cost": 0.0,
                "cost_known": True,
                "cost_label": "No separate charge recorded",
                "priority": "High",
                "reason": (
                    "Daily schedule marker. Local transport expenses "
                    "are estimated separately in the trip budget."
                ),
                "latitude": current_lat,
                "longitude": current_lon,
            })

            current_time = departure_end
            activities_added_today = 0
            lunch_done = False

            # Prioritise indoor activities when rain is likely.
            if is_rainy_day:
                remaining_pool.sort(
                    key=lambda item: (
                        item.get("is_outdoor", 1),
                        -_get_score(item),
                    )
                )
            else:
                remaining_pool.sort(
                    key=lambda item: -_get_score(item)
                )

            pool_index = 0

            while (
                pool_index < len(remaining_pool)
                and activities_added_today < max_daily_acts
            ):
                candidate = remaining_pool[pool_index]

                # Closed-day check.
                closed_day = str(
                    candidate.get("closed_days", "None")
                ).strip()

                closed_days = [
                    day.strip().lower()
                    for day in closed_day.split(",")
                ]

                if weekday_name.lower() in closed_days:
                    pool_index += 1
                    continue

                open_time = parse_time_str(
                    candidate.get("opening_time", "09:00")
                )
                close_time = parse_time_str(
                    candidate.get("closing_time", "18:00")
                )

                act_lat = _get_coordinate(
                    candidate, "latitude", current_lat
                )
                act_lon = _get_coordinate(
                    candidate, "longitude", current_lon
                )

                transit_mins = estimate_travel_time_minutes(
                    current_lat,
                    current_lon,
                    act_lat,
                    act_lon,
                )

                arrival_time = current_time + timedelta(
                    minutes=transit_mins
                )

                duration_value = _valid_number(
                    candidate.get("duration_hours")
                )
                if duration_value is None or duration_value <= 0:
                    duration_value = 1.5

                visit_duration_hours = max(
                    1.0, duration_value * duration_mult
                )
                visit_mins = int(visit_duration_hours * 60)

                departure_time = arrival_time + timedelta(
                    minutes=visit_mins
                )

                # Insert lunch before a visit if arrival would be
                # at or after 13:00.
                if not lunch_done and arrival_time.hour >= 13:
                    lunch_mins = int(
                        lunch_duration_hours * 60
                    )
                    lunch_end = current_time + timedelta(
                        minutes=lunch_mins
                    )

                    day_items.append({
                        "type": "meal",
                        "start_time": format_time_12h(current_time),
                        "end_time": format_time_12h(lunch_end),
                        "activity_name": (
                            "Authentic Regional Cuisine Lunch Break"
                        ),
                        "category": "Food",
                        "duration_hours": lunch_duration_hours,
                        "travel_time_mins": 0,
                        "cost": 250.0 * travelers,
                        "cost_known": True,
                        "cost_label": "Estimated meal cost",
                        "priority": "High",
                        "reason": (
                            "Estimated meal allowance; the actual "
                            "price depends on the restaurant."
                        ),
                        "latitude": current_lat,
                        "longitude": current_lon,
                    })

                    current_time = lunch_end
                    lunch_done = True

                    arrival_time = current_time + timedelta(
                        minutes=transit_mins
                    )
                    departure_time = arrival_time + timedelta(
                        minutes=visit_mins
                    )

                # Verify operating hours and daily end time.
                is_within_hours = (
                    arrival_time >= open_time
                    and departure_time <= close_time
                )

                is_before_night = (
                    departure_time
                    <= day_end_limit + timedelta(minutes=45)
                )

                if is_within_hours and is_before_night:
                    reasons = list(
                        candidate.get(
                            "reasons", ["Recommended highlight"]
                        ) or ["Recommended highlight"]
                    )

                    is_outdoor = candidate.get("is_outdoor", 1)

                    if is_rainy_day and is_outdoor == 0:
                        reasons.insert(
                            0,
                            "Indoor attraction prioritised because "
                            "rain is expected.",
                        )
                    elif (
                        not is_rainy_day
                        and is_outdoor == 1
                        and rain_probability is not None
                    ):
                        reasons.insert(
                            0,
                            "Outdoor sightseeing selected based on "
                            "the available forecast.",
                        )

                    price_per_person = _activity_price(candidate)
                    activity_cost = (
                        price_per_person * travelers
                        if price_per_person is not None
                        else None
                    )

                    if price_per_person is None:
                        cost_label = "Price unknown — verify before visit"
                    elif price_per_person == 0:
                        cost_label = (
                            "Recorded as ₹0 — verify whether entry is free"
                        )
                    else:
                        cost_label = "Estimated activity cost"

                    activity_item = {
                        "type": "activity",
                        "start_time": format_time_12h(arrival_time),
                        "end_time": format_time_12h(departure_time),
                        "activity_id": candidate.get("activity_id"),
                        "activity_name": candidate.get(
                            "activity_name", "Unnamed activity"
                        ),
                        "category": candidate.get(
                            "category", "Sightseeing"
                        ),
                        "duration_hours": round(
                            visit_duration_hours, 1
                        ),
                        "travel_time_mins": transit_mins,
                        "cost": activity_cost,
                        "cost_per_person": price_per_person,
                        "cost_known": price_per_person is not None,
                        "cost_label": cost_label,
                        "rating": _valid_number(
                            candidate.get("rating")
                        ) or 0.0,
                        "popularity": _valid_number(
                            candidate.get("popularity")
                        ) or 0.0,
                        "priority": (
                            "High"
                            if _get_score(candidate) > 0.65
                            else "Medium"
                        ),
                        "reason": reasons[0],
                        "all_reasons": reasons,
                        "description": candidate.get(
                            "description", ""
                        ),
                        "latitude": act_lat,
                        "longitude": act_lon,
                    }

                    day_items.append(activity_item)

                    current_time = departure_time
                    current_lat = act_lat
                    current_lon = act_lon

                    activities_added_today += 1
                    remaining_pool.pop(pool_index)

                else:
                    pool_index += 1

            # Add a meal even if no activity triggered the lunch slot.
            if not lunch_done:
                lunch_mins = int(lunch_duration_hours * 60)
                lunch_end = current_time + timedelta(
                    minutes=lunch_mins
                )

                day_items.append({
                    "type": "meal",
                    "start_time": format_time_12h(current_time),
                    "end_time": format_time_12h(lunch_end),
                    "activity_name": "Afternoon Refreshment & Dining",
                    "category": "Food",
                    "duration_hours": lunch_duration_hours,
                    "travel_time_mins": 0,
                    "cost": 250.0 * travelers,
                    "cost_known": True,
                    "cost_label": "Estimated meal cost",
                    "priority": "High",
                    "reason": (
                        "Estimated meal allowance; actual costs vary "
                        "by restaurant and food preference."
                    ),
                    "latitude": current_lat,
                    "longitude": current_lon,
                })

                current_time = lunch_end

            # Return-to-hotel travel is a time estimate, not a fare.
            hotel_lat = (
                _get_coordinate(hotel_coords, "latitude", current_lat)
                if hotel_coords
                else current_lat
            )
            hotel_lon = (
                _get_coordinate(hotel_coords, "longitude", current_lon)
                if hotel_coords
                else current_lon
            )

            return_travel_mins = estimate_travel_time_minutes(
                current_lat,
                current_lon,
                hotel_lat,
                hotel_lon,
            )

            return_time = current_time + timedelta(
                minutes=return_travel_mins
            )

            day_items.append({
                "type": "logistics",
                "start_time": format_time_12h(current_time),
                "end_time": format_time_12h(return_time),
                "activity_name": "Return to Hotel & Evening Leisure",
                "category": "Logistics",
                "duration_hours": round(
                    return_travel_mins / 60.0, 1
                ),
                "travel_time_mins": return_travel_mins,
                "cost": 0.0,
                "cost_known": True,
                "cost_label": (
                    "Transport fare not included in this schedule item"
                ),
                "priority": "Medium",
                "reason": (
                    "Return-time estimate. Local transportation "
                    "expenses are estimated separately in the budget."
                ),
                "latitude": current_lat,
                "longitude": current_lon,
            })

            days_schedule.append({
                "day_number": day_idx,
                "date": travel_date,
                "date_str": date_key,
                "weekday": weekday_name,
                "formatted_date": formatted_date,
                "day_header": day_header,
                "weather": {
                    "temperature_c": day_temp,
                    "rain_probability_pct": day_rain_prob,
                    "condition": day_condition,
                    "icon": day_icon,
                    "is_rainy": is_rainy_day,
                },
                "weather_adaptation_message": (
                    weather_adaptation_message
                ),
                "items": day_items,
            })

            all_scheduled_items.extend(
                item for item in day_items
                if item["type"] == "activity"
            )

        # -------------------------------------------------
        # ACTIVITY COST TOTALS
        # -------------------------------------------------

        known_activity_cost = sum(
            item["cost"]
            for item in all_scheduled_items
            if item.get("cost") is not None
        )

        unknown_price_count = sum(
            1
            for item in all_scheduled_items
            if item.get("cost") is None
        )

        # Do not report a complete total if any activity price is unknown.
        total_activity_cost = (
            known_activity_cost
            if unknown_price_count == 0
            else None
        )

        ratings = [
            item["rating"]
            for item in all_scheduled_items
            if item.get("rating", 0) > 0
        ]

        average_rating = (
            sum(ratings) / len(ratings)
            if ratings
            else 0.0
        )

        return {
            "days": days_schedule,
            "date_list": date_list,
            "start_date": start_date,
            "end_date": end_date,
            "duration_days": effective_days,
            "total_activities_count": len(all_scheduled_items),
            "total_activity_cost": total_activity_cost,
            "known_activity_cost": known_activity_cost,
            "unknown_price_count": unknown_price_count,
            "activity_cost_is_complete": unknown_price_count == 0,
            "average_rating": round(average_rating, 2),
            "pace": self.pace,
            "journey_info": journey_info,
        }
