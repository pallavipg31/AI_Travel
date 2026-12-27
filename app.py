import streamlit as st
from datetime import date, timedelta
import pandas as pd
import html

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="TripGenius AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# 2. LOGIN
# =========================================================
import auth

if not auth.show_login():
    st.stop()

# =========================================================
# 3. IMPORT PROJECT MODULES
# =========================================================
import config
import clustering
import recommender
import itinerary
import budget
import weather_api
import geolocation
import nlp_parser
import database

# =========================================================
# 4. INITIALIZE BACKEND
# =========================================================
@st.cache_resource
def initialize_backend():
    database.init_db()
    model = clustering.get_cluster_model()
    engine = recommender.TravelRecommender()
    optimizer = budget.BudgetOptimizer()
    return model, engine, optimizer


try:
    cluster_model, rec_engine, budget_opt = initialize_backend()
except Exception as error:
    st.error("TripGenius AI could not initialize its backend.")
    st.code(str(error))
    st.info(
        "Check your installed packages, CSV files, model files, "
        "and the initialization functions in your project modules."
    )
    st.stop()

# =========================================================
# 5. STYLING
# =========================================================
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #f4faf7, #e6f3ee);
}
.block-container {
    max-width: 1350px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}
[data-testid="stSidebar"] {
    background: #e1f1eb;
}
.brand {
    color: #075e59;
    font-size: 2.5rem;
    font-weight: 800;
}
.subtitle {
    color: #587b76;
    margin-bottom: 1.3rem;
}
.hero {
    background: linear-gradient(120deg, #d5eee5, #f0f9f5);
    border: 1px solid #c6e3d8;
    border-radius: 20px;
    padding: 24px;
    margin: 12px 0 24px 0;
}
.section-card {
    background: #e5f3ed;
    padding: 14px 18px;
    border-left: 5px solid #08756c;
    border-radius: 12px;
    margin: 16px 0 10px 0;
}
div.stButton > button[kind="primary"],
div.stFormSubmitButton > button[kind="primary"] {
    background: #075e59;
    color: white;
    border-radius: 12px;
    border: none;
    font-weight: 700;
    min-height: 45px;
}
div.stButton > button[kind="primary"]:hover,
div.stFormSubmitButton > button[kind="primary"]:hover {
    background: #034640;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# 6. SESSION STATE
# =========================================================
today = date.today()

defaults = {
    "origin": "Bengaluru",
    "destination": "Coorg",
    "travelers": 2,
    "trip_budget": 15000,
    "interests": ["Nature", "Adventure"],
    "pace": "Balanced",
    "food_pref": "Vegetarian & Traditional Meals",
    "transport_pref": "Rental Car / Bike",
    "accommodation_pref": "Budget",
    "trip_plan": None,
    "start_date": today + timedelta(days=1),
    "end_date": today + timedelta(days=3),
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# Keep dates valid, including when a previous selection is in the past.
if st.session_state.start_date < today:
    st.session_state.start_date = today

if st.session_state.end_date < st.session_state.start_date:
    st.session_state.end_date = st.session_state.start_date + timedelta(days=2)

# =========================================================
# 7. HEADER
# =========================================================
user = st.session_state.get("authenticated_user") or {}

header_col, user_col = st.columns([4, 1])

with header_col:
    st.markdown(
        '<div class="brand">🌿 TripGenius AI</div>'
        '<div class="subtitle">'
        'Discover more. Plan smarter. Travel your way.'
        '</div>',
        unsafe_allow_html=True
    )

with user_col:
    st.caption(f"Hi, {user.get('full_name', 'Traveler')}!")
    if st.button("🚪 Logout", key="logout_button"):
        auth.logout()

# =========================================================
# 8. DESTINATION DATA
# =========================================================
try:
    destinations_df = rec_engine.destinations_df

    if destinations_df is None or destinations_df.empty:
        st.error("Your destination dataset is empty.")
        st.stop()

    if "destination_name" not in destinations_df.columns:
        st.error(
            "The destinations dataset must contain a "
            "'destination_name' column."
        )
        st.stop()

    destination_names = sorted(
        destinations_df["destination_name"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

except Exception as error:
    st.error("Unable to load destinations.")
    st.code(str(error))
    st.stop()

if not destination_names:
    st.error("No destinations were found in the dataset.")
    st.stop()

if st.session_state.destination not in destination_names:
    st.session_state.destination = destination_names[0]

# =========================================================
# 9. WELCOME BANNER
# =========================================================
st.markdown("""
<div class="hero">
    <h2>Every journey starts with a great plan ✈️</h2>
    <p>
        Build a personalized travel itinerary with machine-learning
        recommendations, weather insights, and estimated expenses.
    </p>
</div>
""", unsafe_allow_html=True)

# =========================================================
# 10. MAIN-PAGE TRAVEL INPUT FORM
# =========================================================
st.markdown("## 🧳 Plan Your Trip")
st.write("Enter your travel details below to get started.")

with st.form("trip_input_form"):
    st.markdown("### 📍 Where and when are you travelling?")

    col1, col2 = st.columns(2)

    with col1:
        origin = st.text_input(
            "Starting location",
            value=st.session_state.origin,
            placeholder="e.g. Bengaluru"
        )

        destination = st.selectbox(
            "Destination",
            options=destination_names,
            index=destination_names.index(
                st.session_state.destination
            )
        )

        start_date = st.date_input(
            "Start date",
            value=max(today, st.session_state.start_date),
            min_value=today
        )

    with col2:
        end_date = st.date_input(
            "End date",
            value=max(
                st.session_state.end_date,
                start_date
            ),
            min_value=start_date
        )

        travelers = st.number_input(
            "Number of travelers",
            min_value=1,
            max_value=10,
            value=int(st.session_state.travelers),
            step=1
        )

        trip_budget = st.number_input(
            "Total trip budget (₹)",
            min_value=1000,
            max_value=500000,
            value=int(st.session_state.trip_budget),
            step=1000
        )

    st.markdown("### 🌟 Personalize your trip")

    interests = st.multiselect(
        "What do you enjoy?",
        options=config.INTEREST_CATEGORIES,
        default=[
            item for item in st.session_state.interests
            if item in config.INTEREST_CATEGORIES
        ],
        help="Choose one or more interests."
    )

    pace = st.selectbox(
        "Travel pace",
        ["Relaxed", "Balanced", "Packed"],
        index=["Relaxed", "Balanced", "Packed"].index(
            st.session_state.pace
        )
    )

    with st.expander("🍽️ Food, transport and accommodation"):
        food_options = list(budget.FOOD_RATES.keys())
        transport_options = list(budget.TRANSPORT_RATES.keys())
        accommodation_options = ["Budget", "Mid-Range", "Luxury"]

        food_pref = st.selectbox(
            "Food preference",
            food_options,
            index=(
                food_options.index(st.session_state.food_pref)
                if st.session_state.food_pref in food_options
                else 0
            )
        )

        transport_pref = st.selectbox(
            "Transport preference",
            transport_options,
            index=(
                transport_options.index(st.session_state.transport_pref)
                if st.session_state.transport_pref in transport_options
                else 0
            )
        )

        accommodation_pref = st.selectbox(
            "Accommodation preference",
            accommodation_options,
            index=(
                accommodation_options.index(
                    st.session_state.accommodation_pref
                )
                if st.session_state.accommodation_pref
                in accommodation_options
                else 0
            )
        )

    generate = st.form_submit_button(
        "✨ Generate My Trip",
        type="primary",
        use_container_width=True
    )

# =========================================================
# 11. SAVE FORM VALUES
# =========================================================
if generate:
    st.session_state.origin = origin.strip()
    st.session_state.destination = destination
    st.session_state.start_date = start_date
    st.session_state.end_date = end_date
    st.session_state.travelers = int(travelers)
    st.session_state.trip_budget = float(trip_budget)
    st.session_state.interests = interests or ["Nature"]
    st.session_state.pace = pace
    st.session_state.food_pref = food_pref
    st.session_state.transport_pref = transport_pref
    st.session_state.accommodation_pref = accommodation_pref

    duration_days = (end_date - start_date).days + 1

    if not origin.strip():
        st.error("Please enter your starting location.")

    elif duration_days < 1 or duration_days > 14:
        st.error("Please choose a trip duration between 1 and 14 days.")

    else:
        # =================================================
        # 12. GENERATE THE TRIP
        # =================================================
        with st.spinner(
            "🌿 Creating your personalized travel itinerary..."
        ):
            try:
                destination_rows = destinations_df[
                    destinations_df["destination_name"].astype(str).str.lower()
                    == destination.lower()
                ]

                if destination_rows.empty:
                    raise ValueError(
                        "Could not find destination coordinates."
                    )

                destination_row = destination_rows.iloc[0]

                destination_coords = {
                    "latitude": float(destination_row["latitude"]),
                    "longitude": float(destination_row["longitude"])
                }

                origin_info = geolocation.resolve_starting_location(
                    origin
                )

                origin_coords = {
                    "latitude": float(origin_info["latitude"]),
                    "longitude": float(origin_info["longitude"])
                }

                travel_dates = [
                    start_date + timedelta(days=i)
                    for i in range(duration_days)
                ]

                # Weather is fetched for the destination, not the origin.
                weather_data = weather_api.get_weather_for_dates(
                    destination_name=destination,
                    lat=destination_coords["latitude"],
                    lon=destination_coords["longitude"],
                    travel_dates=travel_dates
                )

                recommended_activities = (
                    rec_engine.recommend_activities(
                        destination_name=destination,
                        user_interests=st.session_state.interests,
                        total_budget=trip_budget,
                        duration_days=duration_days,
                        travelers=int(travelers),
                        weather_info={
                            "is_rainy": weather_data.get(
                                "summary", {}
                            ).get("has_rain_expected", False)
                        }
                    )
                )

                if recommended_activities is None:
                    recommended_activities = []

                # Choose the accommodation using the existing optimizer.
                hotel = budget_opt.select_hotel(
                    destination,
                    accommodation_pref
                )

                hotel_coords = destination_coords

                if isinstance(hotel, dict):
                    if (
                        hotel.get("latitude") is not None
                        and hotel.get("longitude") is not None
                    ):
                        hotel_coords = {
                            "latitude": float(hotel["latitude"]),
                            "longitude": float(hotel["longitude"])
                        }

                scheduler = itinerary.ItineraryScheduler(
                    pace=pace
                )

                itinerary_plan = scheduler.generate_itinerary(
                    candidate_activities=recommended_activities,
                    start_date=start_date,
                    end_date=end_date,
                    duration_days=duration_days,
                    travelers=int(travelers),
                    hotel_coords=hotel_coords,
                    weather_data=weather_data,
                    origin_name=origin,
                    origin_coords=origin_coords,
                    destination_name=destination,
                    dest_coords=destination_coords
                )

                # Budget calculation uses only known activity prices.
                budget_result = budget_opt.calculate_and_optimize(
                    destination_name=destination,
                    user_budget=trip_budget,
                    duration_days=duration_days,
                    travelers=int(travelers),
                    activity_cost=(
                        itinerary_plan.get("known_activity_cost", 0)
                        if isinstance(itinerary_plan, dict)
                        else 0
                    ),
                    preferred_accommodation=accommodation_pref,
                    preferred_transport=transport_pref,
                    preferred_food=food_pref
                )

                # Warn users when activity prices are missing.
                unknown_price_count = (
                    itinerary_plan.get("unknown_price_count", 0)
                    if isinstance(itinerary_plan, dict)
                    else 0
                )

                if unknown_price_count > 0:
                    st.warning(
                        f"{unknown_price_count} activities have unknown entry prices. "
                        "The budget includes only known activity costs, so your "
                        "actual trip cost may be higher."
                    )

                st.session_state.trip_plan = {
                    "origin": origin,
                    "destination": destination,
                    "start_date": start_date,
                    "end_date": end_date,
                    "duration_days": duration_days,
                    "travelers": int(travelers),
                    "budget": trip_budget,
                    "interests": st.session_state.interests,
                    "pace": pace,
                    "weather": weather_data,
                    "itinerary": itinerary_plan,
                    "budget_result": budget_result,
                    "activities": recommended_activities
                }

                st.success("Your itinerary is ready!")
                st.rerun()

            except Exception as error:
                st.error("We couldn't generate your trip.")
                st.exception(error)

# =========================================================
# 13. RESULTS
# =========================================================
trip = st.session_state.trip_plan

if not trip:
    st.markdown("---")
    st.markdown("### 🌍 What TripGenius AI offers")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("#### 🤖 ML recommendations")
        st.write("Discover activities based on your interests.")

    with c2:
        st.markdown("#### 🌦️ Weather insights")
        st.write("Review available destination weather forecasts.")

    with c3:
        st.markdown("#### 💰 Budget planning")
        st.write("Estimate costs and compare them with your budget.")

else:
    st.markdown("---")
    st.markdown("## 🗺️ Your Travel Plan")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Destination", trip["destination"])
    c2.metric("Duration", f'{trip["duration_days"]} days')
    c3.metric("Travelers", trip["travelers"])
    c4.metric("Budget", f'₹{trip["budget"]:,.0f}')

    tab1, tab2, tab3, tab4 = st.tabs([
        "🗺️ Itinerary",
        "💰 Budget",
        "🌦️ Weather",
        "🤖 Recommendations"
    ])

    # =====================================================
    # 14. ITINERARY TAB
    # =====================================================
    with tab1:
        plan = trip.get("itinerary", {})
        days = plan.get("days", []) if isinstance(plan, dict) else []

        if not days:
            st.warning(
                "No daily itinerary was returned. Check itinerary.py "
                "and the recommended activity data."
            )

        # Display intercity journey information if available.
        journey = (
            plan.get("journey_info", {})
            if isinstance(plan, dict)
            else {}
        )

        if journey:
            st.subheader("🚗 Your Journey")

            journey_col1, journey_col2, journey_col3 = st.columns(3)

            with journey_col1:
                st.metric(
                    "Starting point",
                    journey.get("origin", trip.get("origin", "Unknown"))
                )

            with journey_col2:
                st.metric(
                    "Destination",
                    journey.get(
                        "destination",
                        trip.get("destination", "Unknown")
                    )
                )

            with journey_col3:
                distance = journey.get("distance_km")

                if isinstance(distance, (int, float)):
                    distance_label = f"~{distance:,.0f} km"
                else:
                    distance_label = "Unavailable"

                st.metric("Estimated distance", distance_label)

            st.info(
                journey.get(
                    "journey_text",
                    "Intercity travel estimate is unavailable."
                )
            )

            st.caption(
                "Driving distance and time are rough estimates, not live "
                "navigation. Intercity fares are not included unless "
                "separately estimated."
            )

            st.divider()

        for day_data in days:
            if not isinstance(day_data, dict):
                continue

            day_title = day_data.get(
                "day_header",
                f'Day {day_data.get("day_number", "")} — '
                f'{day_data.get("formatted_date", "")}'
            )

            st.markdown(
                f'<div class="section-card">'
                f'<h3>{html.escape(str(day_title))}</h3>'
                f'</div>',
                unsafe_allow_html=True
            )

            daily_weather = day_data.get("weather", {})

            if daily_weather:
                st.info(
                    f'{daily_weather.get("icon", "🌤️")} '
                    f'{daily_weather.get("condition", "Weather unavailable")} · '
                    f'{daily_weather.get("temperature_c", "N/A")}°C · '
                    f'Rain probability: '
                    f'{daily_weather.get("rain_probability_pct", "N/A")}%'
                )

            if day_data.get("weather_adaptation_message"):
                st.warning(day_data["weather_adaptation_message"])

            # Daily activities are stored in "items".
            for item in day_data.get("items", []):
                if not isinstance(item, dict):
                    continue

                item_type = item.get("type", "activity")

                icons = {
                    "activity": "📍",
                    "meal": "🍽️",
                    "logistics": "🚗"
                }

                icon = icons.get(item_type, "📌")

                activity_name = item.get(
                    "activity_name",
                    "Travel activity"
                )

                with st.container(border=True):
                    st.markdown(f"### {icon} {activity_name}")

                    st.write(
                        f'🕒 **Time:** {item.get("start_time", "N/A")} – '
                        f'{item.get("end_time", "N/A")}'
                    )

                    st.write(
                        f'🏷️ **Category:** {item.get("category", "N/A")}'
                    )

                    st.write(
                        f'⏱️ **Duration:** '
                        f'{item.get("duration_hours", 0)} hours'
                        f' · 🚘 **Travel time:** '
                        f'{item.get("travel_time_mins", 0)} minutes'
                    )

                    # Do not display missing activity prices as ₹0.
                    cost = item.get("cost")
                    cost_label = item.get("cost_label", "")

                    if item_type == "activity" and cost is None:
                        st.write(
                            "💰 **Entry cost:** Unknown — verify before visiting"
                        )

                    elif item_type == "activity" and cost == 0:
                        st.write(
                            "💰 **Entry cost:** ₹0 recorded — verify free entry"
                        )

                    elif cost is not None:
                        try:
                            st.write(
                                f"💰 **Estimated cost:** ₹{float(cost):,.0f}"
                            )
                        except (TypeError, ValueError):
                            st.write("💰 **Cost:** Not available")

                    else:
                        st.write("💰 **Cost:** Not available")

                    if cost_label:
                        st.caption(str(cost_label))

                    if item.get("rating") is not None:
                        st.write(f'⭐ **Rating:** {item["rating"]}')

                    if item.get("description"):
                        st.write(item["description"])

                    if item.get("reason"):
                        st.caption(f'🤖 {item["reason"]}')

                    reasons = item.get("all_reasons", [])

                    if reasons:
                        with st.expander("Why this was recommended"):
                            for reason in reasons:
                                st.write(f"• {reason}")

    # =====================================================
    # 15. BUDGET TAB
    # =====================================================
    with tab2:
        st.subheader("💰 Trip budget breakdown")

        budget_result = trip.get("budget_result", {})

        if isinstance(budget_result, dict):
            numeric_items = {
                key: value
                for key, value in budget_result.items()
                if isinstance(value, (int, float))
                and not isinstance(value, bool)
            }

            if numeric_items:
                columns = st.columns(
                    min(4, len(numeric_items))
                )

                for index, (key, value) in enumerate(
                    numeric_items.items()
                ):
                    columns[index % len(columns)].metric(
                        key.replace("_", " ").title(),
                        f"₹{value:,.0f}"
                    )

            for key, value in budget_result.items():
                if isinstance(value, (dict, list)):
                    with st.expander(
                        key.replace("_", " ").title()
                    ):
                        st.json(value)

                elif not isinstance(
                    value, (int, float, bool)
                ):
                    st.write(
                        f'**{key.replace("_", " ").title()}:** {value}'
                    )

        else:
            st.write(budget_result)

        # Clearly communicate when activity costs are incomplete.
        plan = trip.get("itinerary", {})

        if isinstance(plan, dict):
            unknown_price_count = plan.get("unknown_price_count", 0)

            if unknown_price_count > 0:
                st.warning(
                    f"{unknown_price_count} activities have unknown prices. "
                    "The budget uses known activity costs only, so the "
                    "actual trip cost may be higher."
                )

        st.caption(
            "All amounts are estimates and may differ from actual prices."
        )

    # =====================================================
    # 16. WEATHER TAB
    # =====================================================
    with tab3:
        weather = trip.get("weather", {})
        summary = weather.get("summary", {})

        w1, w2, w3 = st.columns(3)

        w1.metric(
            "Average temperature",
            f'{summary.get("avg_temperature_c", "N/A")} °C'
        )

        w2.metric(
            "Average rain probability",
            f'{summary.get("avg_rain_probability_pct", "N/A")}%'
        )

        w3.metric(
            "Overall condition",
            summary.get("overall_condition", "Unavailable")
        )

        if summary.get("horizon_notice"):
            st.warning(summary["horizon_notice"])

        st.caption(
            "Weather information is based on available forecast data. "
            "Forecast coverage may not extend to every date in your trip."
        )

        forecasts = weather.get("daily_forecasts", {})

        if forecasts:
            for forecast_date, forecast in forecasts.items():
                with st.container(border=True):
                    st.markdown(
                        f'### {forecast.get("icon", "🌤️")} '
                        f'{forecast.get("weekday", "")}, '
                        f'{forecast.get("formatted_date", forecast_date)}'
                    )

                    st.write(
                        f'**Condition:** '
                        f'{forecast.get("condition", "N/A")}'
                    )

                    st.write(
                        f'**Temperature:** '
                        f'{forecast.get("temperature_c", "N/A")}°C'
                    )

                    st.write(
                        f'**Rain probability:** '
                        f'{forecast.get("rain_probability_pct", "N/A")}%'
                    )

        else:
            st.info(
                "Weather data is unavailable. Check your API key "
                "and internet connection."
            )

    # =====================================================
    # 17. RECOMMENDATIONS TAB
    # =====================================================
    with tab4:
        activities = trip.get("activities", [])

        if isinstance(activities, pd.DataFrame):
            st.dataframe(
                activities,
                use_container_width=True,
                hide_index=True
            )

        elif activities:
            for index, activity in enumerate(activities, start=1):
                if not isinstance(activity, dict):
                    st.write(f"{index}. {activity}")
                    continue

                name = (
                    activity.get("activity_name")
                    or activity.get("name")
                    or activity.get("title")
                    or f"Activity {index}"
                )

                with st.container(border=True):
                    st.markdown(f"### {index}. {name}")

                    if activity.get("category"):
                        st.write(
                            f'**Category:** {activity["category"]}'
                        )

                    if activity.get("rating") is not None:
                        st.write(
                            f'**Rating:** {activity["rating"]}'
                        )

                    if activity.get("description"):
                        st.write(activity["description"])

                    if activity.get("reason"):
                        st.caption(activity["reason"])

        else:
            st.info("No recommendations are available.")

# =========================================================
# 18. FOOTER
# =========================================================
st.markdown("---")
st.caption(
    "🌿 TripGenius AI | Personalized travel planning powered by ML"
)