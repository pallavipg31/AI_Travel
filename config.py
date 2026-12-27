import os
from pathlib import Path
from dotenv import load_dotenv

# --------------------------------------------------
# LOAD ENVIRONMENT VARIABLES
# --------------------------------------------------

load_dotenv()


# --------------------------------------------------
# PROJECT DIRECTORIES
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
DATABASE_DIR = BASE_DIR / "database"


# Create directories automatically if they don't exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
DATABASE_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# DATA FILE PATHS
# --------------------------------------------------

DESTINATIONS_CSV = DATA_DIR / "destinations.csv"
ACTIVITIES_CSV = DATA_DIR / "activities.csv"
HOTELS_CSV = DATA_DIR / "hotels.csv"


# --------------------------------------------------
# MACHINE LEARNING MODEL PATHS
# --------------------------------------------------

KMEANS_MODEL_PATH = MODELS_DIR / "kmeans.pkl"
SCALER_MODEL_PATH = MODELS_DIR / "scaler.pkl"


# --------------------------------------------------
# DATABASE
# --------------------------------------------------

DATABASE_PATH = DATABASE_DIR / "travel.db"


# --------------------------------------------------
# API KEYS
# --------------------------------------------------

OPENWEATHER_API_KEY = os.getenv(
    "OPENWEATHER_API_KEY",
    ""
)

GEMINI_API_KEY = os.getenv(
    "GEMINI_API_KEY",
    ""
)


# --------------------------------------------------
# RECOMMENDATION WEIGHTS
# --------------------------------------------------

INTEREST_WEIGHT = 0.35
CLUSTER_WEIGHT = 0.15
RATING_WEIGHT = 0.15
POPULARITY_WEIGHT = 0.10
WEATHER_WEIGHT = 0.15
BUDGET_WEIGHT = 0.10


# --------------------------------------------------
# WEATHER SETTINGS
# --------------------------------------------------

LIVE_WEATHER_FORECAST_HORIZON_DAYS = 5

DEFAULT_COUNTRY = "India"


# --------------------------------------------------
# TRAVEL SETTINGS
# --------------------------------------------------

AVERAGE_INTERCITY_SPEED_KMH = 50.0


# --------------------------------------------------
# MACHINE LEARNING SETTINGS
# --------------------------------------------------

DEFAULT_N_CLUSTERS = 5

RANDOM_STATE = 42


# --------------------------------------------------
# TRAVEL PACE CONFIGURATION
# --------------------------------------------------

PACE_CONFIG = {

    "Relaxed": {

        "start_time": "10:00",

        "end_time": "18:00",

        "max_activities": 3,

        "duration_multiplier": 1.25,

        "lunch_duration_hours": 1.5,

        "description":
            "Slow, scenic, and restorative pace with ample leisure time."
    },


    "Balanced": {

        "start_time": "09:00",

        "end_time": "19:00",

        "max_activities": 4,

        "duration_multiplier": 1.0,

        "lunch_duration_hours": 1.0,

        "description":
            "Standard balanced pace covering major highlights without rushing."
    },


    "Packed": {

        "start_time": "08:30",

        "end_time": "20:30",

        "max_activities": 6,

        "duration_multiplier": 0.85,

        "lunch_duration_hours": 0.75,

        "description":
            "High-energy itinerary maximizing spots visited each day."
    }
}


# --------------------------------------------------
# MACHINE LEARNING FEATURES
# --------------------------------------------------

NUMERICAL_FEATURES = [

    "nature_score",

    "adventure_score",

    "heritage_score",

    "beach_score",

    "temple_score",

    "shopping_score",

    "food_score",

    "relaxation_score",

    "wildlife_score",

    "photography_score",

    "avg_cost_per_day",

    "popularity_score",

    "tourist_rating"
]


# --------------------------------------------------
# INTEREST CATEGORIES
# --------------------------------------------------

INTEREST_CATEGORIES = [

    "Nature",

    "Adventure",

    "Heritage",

    "Temples",

    "Beaches",

    "Shopping",

    "Food",

    "Relaxation",

    "Wildlife",

    "Photography"
]