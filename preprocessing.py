
"""
Data loading, cleaning, validation, and preprocessing routines.
"""
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

import config


def load_destinations_data(
    file_path: Path = config.DESTINATIONS_CSV,
) -> pd.DataFrame:
    """Load and validate the destinations dataset."""
    if not file_path.exists():
        raise FileNotFoundError(
            f"Destinations file not found at: {file_path}"
        )

    df = pd.read_csv(file_path)

    string_columns = [
        "destination_name",
        "state",
        "country",
        "best_season",
        "description",
    ]

    for col in string_columns:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str).str.strip()

    # Fill missing ML features with column medians.
    for col in config.NUMERICAL_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            median_value = df[col].median()

            if pd.notna(median_value):
                df[col] = df[col].fillna(median_value)

    return df


def load_activities_data(
    file_path: Path = config.ACTIVITIES_CSV,
) -> pd.DataFrame:
    """
    Load and clean activities.

    Missing prices remain NaN (unknown), rather than becoming zero.
    An explicit price of 0 is preserved but must be verified before
    describing an activity as free.
    """
    if not file_path.exists():
        raise FileNotFoundError(
            f"Activities file not found at: {file_path}"
        )

    df = pd.read_csv(file_path)

    string_columns = [
        "destination_name",
        "activity_name",
        "category",
        "opening_time",
        "closing_time",
        "weather_dependency",
        "closed_days",
        "description",
    ]

    for col in string_columns:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str).str.strip()

    # Provide safe defaults for optional columns if they are absent.
    if "duration_hours" not in df.columns:
        df["duration_hours"] = 1.5

    if "cost_per_person" not in df.columns:
        df["cost_per_person"] = np.nan

    if "rating" not in df.columns:
        df["rating"] = 4.5

    if "popularity" not in df.columns:
        df["popularity"] = 0.8

    if "is_outdoor" not in df.columns:
        df["is_outdoor"] = 1

    df["duration_hours"] = (
        pd.to_numeric(df["duration_hours"], errors="coerce")
        .fillna(1.5)
    )

    # IMPORTANT: Do not fill missing prices with 0.
    df["cost_per_person"] = pd.to_numeric(
        df["cost_per_person"], errors="coerce"
    )

    # True means a numeric price was supplied, not necessarily verified.
    df["cost_known"] = df["cost_per_person"].notna()

    # This only identifies explicit zero prices. It does NOT verify
    # that the attraction actually offers free entry.
    df["zero_price_recorded"] = (
        df["cost_known"] & df["cost_per_person"].eq(0)
    )

    df["rating"] = (
        pd.to_numeric(df["rating"], errors="coerce")
        .fillna(4.5)
    )

    df["popularity"] = (
        pd.to_numeric(df["popularity"], errors="coerce")
        .fillna(0.8)
    )

    df["is_outdoor"] = (
        pd.to_numeric(df["is_outdoor"], errors="coerce")
        .fillna(1)
        .astype(int)
    )

    return df


def load_hotels_data(
    file_path: Path = config.HOTELS_CSV,
) -> pd.DataFrame:
    """Load and clean hotel data."""
    if not file_path.exists():
        raise FileNotFoundError(
            f"Hotels file not found at: {file_path}"
        )

    df = pd.read_csv(file_path)

    string_columns = [
        "destination_name",
        "hotel_name",
        "category",
        "amenities",
    ]

    for col in string_columns:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str).str.strip()

    if "price_per_night" in df.columns:
        df["price_per_night"] = pd.to_numeric(
            df["price_per_night"], errors="coerce"
        ).fillna(2500.0)

    if "rating" in df.columns:
        df["rating"] = pd.to_numeric(
            df["rating"], errors="coerce"
        ).fillna(4.5)

    return df


def get_feature_matrix(
    df: pd.DataFrame,
    feature_cols: List[str] = config.NUMERICAL_FEATURES,
) -> np.ndarray:
    """Extract and validate numerical features for machine learning."""
    available_cols = [
        col for col in feature_cols if col in df.columns
    ]

    if len(available_cols) < len(feature_cols):
        missing = set(feature_cols) - set(available_cols)
        raise ValueError(f"Missing required ML features: {missing}")

    matrix = df[available_cols].to_numpy(dtype=float)

    # Replace invalid values in ML features.
    matrix = np.nan_to_num(
        matrix,
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    )

    return matrix
