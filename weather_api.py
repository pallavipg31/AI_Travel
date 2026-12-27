"""
Weather API Module
AI Travel Itinerary Recommendation System

Uses OpenWeatherMap 5-day / 3-hour forecast API.
Weather is fetched using the destination coordinates.
"""

import requests
import config


# ---------------------------------------------------------
# WEATHER ICON
# ---------------------------------------------------------

def get_weather_icon(description):

    description = description.lower()

    if "thunderstorm" in description:
        return "⛈️"

    if "rain" in description:
        return "🌧️"

    if "drizzle" in description:
        return "🌦️"

    if "snow" in description:
        return "❄️"

    if "clear" in description:
        return "☀️"

    if "cloud" in description:
        return "☁️"

    if "mist" in description or "fog" in description:
        return "🌫️"

    return "🌤️"


# ---------------------------------------------------------
# GET RAW WEATHER FORECAST
# ---------------------------------------------------------

def get_weather_forecast(latitude, longitude):

    api_key = config.OPENWEATHER_API_KEY

    if not api_key:

        return {
            "success": False,
            "message": "OpenWeather API key is not configured.",
            "forecast": []
        }


    url = (
        "https://api.openweathermap.org/data/2.5/forecast"
    )


    params = {

        "lat": latitude,

        "lon": longitude,

        "appid": api_key,

        "units": "metric"
    }


    try:

        response = requests.get(
            url,
            params=params,
            timeout=10
        )


        if response.status_code != 200:

            return {

                "success": False,

                "message":
                    f"OpenWeather API error: "
                    f"{response.status_code} - "
                    f"{response.text}",

                "forecast": []
            }


        data = response.json()

        forecast = []


        for item in data.get("list", []):

            weather_info = (
                item.get("weather", [{}])[0]
            )


            rain_data = item.get(
                "rain",
                {}
            )


            rain_mm = rain_data.get(
                "3h",
                0
            )


            # OpenWeather probability of precipitation
            rain_probability = (
                item.get("pop", 0) * 100
            )


            forecast.append({

                "datetime":
                    item.get("dt_txt", ""),

                "date":
                    item.get(
                        "dt_txt",
                        ""
                    ).split(" ")[0],

                "time":
                    item.get(
                        "dt_txt",
                        ""
                    ).split(" ")[1],

                "temperature_c":
                    round(
                        item.get(
                            "main",
                            {}
                        ).get(
                            "temp",
                            0
                        ),
                        1
                    ),

                "feels_like_c":
                    round(
                        item.get(
                            "main",
                            {}
                        ).get(
                            "feels_like",
                            0
                        ),
                        1
                    ),

                "humidity":
                    item.get(
                        "main",
                        {}
                    ).get(
                        "humidity",
                        0
                    ),

                "condition":
                    weather_info.get(
                        "description",
                        "Unknown"
                    ).title(),

                "icon":
                    get_weather_icon(
                        weather_info.get(
                            "description",
                            ""
                        )
                    ),

                "rain_mm":
                    round(
                        rain_mm,
                        2
                    ),

                "rain_probability_pct":
                    round(
                        rain_probability
                    ),

                "wind_speed":
                    item.get(
                        "wind",
                        {}
                    ).get(
                        "speed",
                        0
                    )
            })


        return {

            "success": True,

            "forecast": forecast
        }


    except requests.exceptions.RequestException as e:

        return {

            "success": False,

            "message":
                f"Weather connection error: {e}",

            "forecast": []
        }


# ---------------------------------------------------------
# WEATHER SCORE
# ---------------------------------------------------------

def calculate_weather_score(
    temperature,
    rain_probability,
    condition
):

    score = 1.0

    condition_lower = condition.lower()


    if "thunderstorm" in condition_lower:

        score -= 0.50

    elif "heavy rain" in condition_lower:

        score -= 0.45

    elif "rain" in condition_lower:

        score -= 0.25

    elif "drizzle" in condition_lower:

        score -= 0.15


    if temperature < 10 or temperature > 38:

        score -= 0.20

    elif temperature < 15 or temperature > 35:

        score -= 0.10


    if rain_probability >= 70:

        score -= 0.20

    elif rain_probability >= 40:

        score -= 0.10


    return max(
        0.0,
        min(
            1.0,
            score
        )
    )


# ---------------------------------------------------------
# AVERAGE
# ---------------------------------------------------------

def calculate_average(values):

    if not values:

        return 0

    return sum(values) / len(values)


# ---------------------------------------------------------
# WEATHER FOR SELECTED TRAVEL DATES
# ---------------------------------------------------------

def get_weather_for_dates(
    destination_name,
    lat,
    lon,
    travel_dates
):

    raw_result = get_weather_forecast(
        lat,
        lon
    )


    # -----------------------------------------------------
    # API FAILED
    # -----------------------------------------------------

    if not raw_result["success"]:

        return {

            "destination":
                destination_name,

            "latitude":
                lat,

            "longitude":
                lon,

            "daily_forecasts": {},

            "summary": {

                "avg_temperature_c":
                    "N/A",

                "avg_rain_probability_pct":
                    0,

                "overall_condition":
                    "Weather unavailable",

                "icon":
                    "⚠️",

                "has_rain_expected":
                    False,

                "horizon_notice":
                    raw_result.get(
                        "message",
                        "Weather unavailable."
                    )
            }
        }


    # -----------------------------------------------------
    # GROUP FORECAST BY DATE
    # -----------------------------------------------------

    raw_forecast = raw_result[
        "forecast"
    ]


    grouped = {}


    for item in raw_forecast:

        item_date = item["date"]


        if item_date not in grouped:

            grouped[item_date] = []


        grouped[item_date].append(
            item
        )


    daily_forecasts = {}

    temperatures = []

    rain_probabilities = []

    rain_expected = False

    unavailable_dates = []


    # -----------------------------------------------------
    # PROCESS EACH TRAVEL DATE
    # -----------------------------------------------------

    for travel_date in travel_dates:

        date_string = (
            travel_date.strftime(
                "%Y-%m-%d"
            )
        )


        day_forecasts = grouped.get(
            date_string,
            []
        )


        # No forecast available
        if not day_forecasts:

            unavailable_dates.append(
                travel_date.strftime(
                    "%d %b %Y"
                )
            )

            continue


        # -------------------------------------------------
        # TEMPERATURE
        # -------------------------------------------------

        daily_temperature = calculate_average(
            [
                x["temperature_c"]
                for x in day_forecasts
            ]
        )


        # -------------------------------------------------
        # RAIN
        # -------------------------------------------------

        rain_probabilities_for_day = [

            x.get(
                "rain_probability_pct",
                0
            )

            for x in day_forecasts
        ]


        daily_rain_probability = max(
            rain_probabilities_for_day
        )


        total_rain = sum(

            x.get(
                "rain_mm",
                0
            )

            for x in day_forecasts
        )


        # -------------------------------------------------
        # MOST COMMON CONDITION
        # -------------------------------------------------

        conditions = [

            x["condition"]
            for x in day_forecasts
        ]


        most_common_condition = max(
            set(conditions),
            key=conditions.count
        )


        icon = get_weather_icon(
            most_common_condition
        )


        # -------------------------------------------------
        # WEATHER SCORE
        # -------------------------------------------------

        weather_score = (
            calculate_weather_score(

                daily_temperature,

                daily_rain_probability,

                most_common_condition
            )
        )


        # -------------------------------------------------
        # RAIN EXPECTED
        # -------------------------------------------------

        if (
            daily_rain_probability >= 40
            or total_rain > 0
        ):

            rain_expected = True


        # -------------------------------------------------
        # DAILY FORECAST OBJECT
        # -------------------------------------------------

        daily_forecasts[
            date_string
        ] = {

            "date":
                date_string,

            "formatted_date":
                travel_date.strftime(
                    "%d %b %Y"
                ),

            "weekday":
                travel_date.strftime(
                    "%A"
                ),

            "temperature_c":
                round(
                    daily_temperature,
                    1
                ),

            "rain_probability_pct":
                round(
                    daily_rain_probability
                ),

            "rain_mm":
                round(
                    total_rain,
                    2
                ),

            "condition":
                most_common_condition,

            "icon":
                icon,

            "weather_score":
                round(
                    weather_score,
                    2
                ),

            "available":
                True
        }


        temperatures.append(
            daily_temperature
        )


        rain_probabilities.append(
            daily_rain_probability
        )


    # -----------------------------------------------------
    # SUMMARY
    # -----------------------------------------------------

    if temperatures:

        avg_temperature = round(
            calculate_average(
                temperatures
            ),
            1
        )

    else:

        avg_temperature = "N/A"


    if rain_probabilities:

        avg_rain_probability = round(
            calculate_average(
                rain_probabilities
            )
        )

    else:

        avg_rain_probability = 0


    # -----------------------------------------------------
    # OVERALL CONDITION
    # -----------------------------------------------------

    if rain_expected:

        overall_condition = (
            "Rain expected"
        )

        overall_icon = "🌧️"


    elif temperatures:

        overall_condition = (
            "Generally favorable"
        )

        overall_icon = "🌤️"


    else:

        overall_condition = (
            "Live forecast unavailable"
        )

        overall_icon = "⚠️"


    # -----------------------------------------------------
    # FORECAST HORIZON NOTICE
    # -----------------------------------------------------

    if unavailable_dates:

        horizon_notice = (

            "Live forecast is not available "
            "for: "

            + ", ".join(
                unavailable_dates
            )

            + ". Weather has not been invented. "
              "The itinerary can use destination "
              "suitability data for those dates."
        )

    else:

        horizon_notice = ""


    # -----------------------------------------------------
    # FINAL RESULT
    # -----------------------------------------------------

    return {

        "destination":
            destination_name,

        "latitude":
            lat,

        "longitude":
            lon,

        "daily_forecasts":
            daily_forecasts,

        "summary": {

            "avg_temperature_c":
                avg_temperature,

            "avg_rain_probability_pct":
                avg_rain_probability,

            "overall_condition":
                overall_condition,

            "icon":
                overall_icon,

            "has_rain_expected":
                rain_expected,

            "horizon_notice":
                horizon_notice
        }
    }