"""SQLite persistence layer for TripGenius AI.

Keeps the existing public function names so app.py and other modules can
continue calling database.init_db(), save_itinerary(), and the retrieval helpers.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import config
import preprocessing


def get_db_connection() -> sqlite3.Connection:
    """Return a configured SQLite connection with named-row access and FKs."""
    db_path = Path(config.DATABASE_PATH)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 30000")
    return conn


def _table_is_empty(conn: sqlite3.Connection, table_name: str) -> bool:
    # table_name is an internal constant, never user input.
    return conn.execute(f'SELECT NOT EXISTS (SELECT 1 FROM "{table_name}" LIMIT 1)').fetchone()[0] == 1


def _normalise_value(value: Any) -> Any:
    """Convert pandas/numpy missing values and scalar values for sqlite3."""
    if value is None:
        return None
    # pandas.NA / NaN / NaT without requiring pandas as a hard dependency here.
    try:
        import pandas as pd
        if pd.isna(value):
            return None
    except (ImportError, TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        try:
            value = value.item()
        except (ValueError, TypeError):
            pass
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, bool):
        return int(value)
    return value


def _seed_dataframe(conn: sqlite3.Connection, table_name: str, dataframe: Any) -> int:
    """Insert a dataframe into an existing schema without dropping its table."""
    if dataframe is None or dataframe.empty:
        return 0

    existing = {
        row["name"]
        for row in conn.execute(f'PRAGMA table_info("{table_name}")').fetchall()
    }
    columns = [column for column in dataframe.columns if column in existing]
    if not columns:
        raise ValueError(
            f"No CSV columns match the '{table_name}' table. "
            f"CSV columns: {list(dataframe.columns)}"
        )

    placeholders = ", ".join("?" for _ in columns)
    quoted_columns = ", ".join(f'"{column}"' for column in columns)
    sql = f'INSERT INTO "{table_name}" ({quoted_columns}) VALUES ({placeholders})'
    values = [
        tuple(_normalise_value(row[column]) for column in columns)
        for _, row in dataframe.iterrows()
    ]
    if values:
        conn.executemany(sql, values)
    return len(values)


def _populate_master_data(conn: sqlite3.Connection) -> Dict[str, int]:
    """Seed each empty master table from its CSV, preserving schema constraints."""
    loaders = (
        ("destinations", preprocessing.load_destinations_data),
        ("activities", preprocessing.load_activities_data),
        ("hotels", preprocessing.load_hotels_data),
    )
    counts: Dict[str, int] = {}
    for table_name, loader in loaders:
        if not _table_is_empty(conn, table_name):
            counts[table_name] = 0
            continue
        dataframe = loader()  # Keep missing-file errors visible to init_db caller/log.
        counts[table_name] = _seed_dataframe(conn, table_name, dataframe)
    return counts


def init_db() -> None:
    """Create tables and seed empty master tables from CSV datasets when available."""
    conn = get_db_connection()
    try:
        with conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS users (
                    user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS destinations (
                    destination_id INTEGER PRIMARY KEY,
                    destination_name TEXT NOT NULL UNIQUE,
                    state TEXT,
                    country TEXT DEFAULT 'India',
                    latitude REAL,
                    longitude REAL,
                    nature_score REAL,
                    adventure_score REAL,
                    heritage_score REAL,
                    beach_score REAL,
                    temple_score REAL,
                    shopping_score REAL,
                    food_score REAL,
                    relaxation_score REAL,
                    wildlife_score REAL,
                    photography_score REAL,
                    avg_cost_per_day REAL,
                    popularity_score REAL,
                    tourist_rating REAL,
                    ideal_duration_days INTEGER,
                    best_season TEXT,
                    description TEXT
                );

                CREATE TABLE IF NOT EXISTS activities (
                    activity_id INTEGER PRIMARY KEY,
                    destination_name TEXT NOT NULL,
                    activity_name TEXT NOT NULL,
                    category TEXT,
                    duration_hours REAL,
                    cost_per_person REAL,
                    rating REAL,
                    popularity REAL,
                    opening_time TEXT,
                    closing_time TEXT,
                    is_outdoor INTEGER,
                    weather_dependency TEXT,
                    closed_days TEXT DEFAULT 'None',
                    latitude REAL,
                    longitude REAL,
                    description TEXT
                );

                CREATE TABLE IF NOT EXISTS hotels (
                    hotel_id INTEGER PRIMARY KEY,
                    destination_name TEXT NOT NULL,
                    hotel_name TEXT NOT NULL,
                    category TEXT,
                    price_per_night REAL,
                    rating REAL,
                    amenities TEXT,
                    latitude REAL,
                    longitude REAL
                );

                CREATE TABLE IF NOT EXISTS itineraries (
                    itinerary_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_name TEXT DEFAULT 'Guest Explorer',
                    title TEXT NOT NULL,
                    starting_location TEXT NOT NULL,
                    starting_latitude REAL,
                    starting_longitude REAL,
                    destination TEXT NOT NULL,
                    destination_latitude REAL,
                    destination_longitude REAL,
                    start_date TEXT NOT NULL,
                    end_date TEXT NOT NULL,
                    number_of_days INTEGER NOT NULL,
                    travelers INTEGER NOT NULL,
                    budget REAL NOT NULL,
                    total_estimated_cost REAL NOT NULL,
                    travel_pace TEXT NOT NULL,
                    interests_json TEXT,
                    weather_condition TEXT,
                    hotel_name TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS itinerary_items (
                    item_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    itinerary_id INTEGER NOT NULL,
                    day_number INTEGER NOT NULL,
                    start_time TEXT NOT NULL,
                    end_time TEXT NOT NULL,
                    activity_name TEXT NOT NULL,
                    category TEXT,
                    cost REAL,
                    travel_time_mins INTEGER,
                    reason TEXT,
                    latitude REAL,
                    longitude REAL,
                    FOREIGN KEY (itinerary_id) REFERENCES itineraries (itinerary_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS recommendations (
                    rec_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    itinerary_id INTEGER NOT NULL,
                    activity_name TEXT NOT NULL,
                    category TEXT,
                    score REAL,
                    reason TEXT,
                    FOREIGN KEY (itinerary_id) REFERENCES itineraries (itinerary_id) ON DELETE CASCADE
                );
            """)

            try:
                counts = _populate_master_data(conn)
                if any(counts.values()):
                    print("TripGenius master data seeded:", counts)
            except (FileNotFoundError, ValueError, KeyError) as exc:
                # The app can still start for pages that don't need master data;
                # show a clear warning instead of silently swallowing the problem.
                print(f"TripGenius database seeding warning: {exc}")
    finally:
        conn.close()


def _as_date_string(value: Union[date, str], field_name: str) -> str:
    if isinstance(value, datetime):
        parsed = value.date()
    elif isinstance(value, date):
        parsed = value
    else:
        try:
            parsed = datetime.strptime(str(value), "%Y-%m-%d").date()
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field_name} must use YYYY-MM-DD format") from exc
    return parsed.isoformat()


def _optional_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        import math
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def save_itinerary(
    user_name: str,
    title: str,
    destination: str,
    starting_location: str = "Bengaluru",
    starting_latitude: Optional[float] = 12.9716,
    starting_longitude: Optional[float] = 77.5946,
    destination_latitude: Optional[float] = 12.4244,
    destination_longitude: Optional[float] = 75.7382,
    start_date: Union[date, str] = "2026-10-15",
    end_date: Union[date, str] = "2026-10-17",
    number_of_days: Optional[int] = None,
    travelers: int = 2,
    budget: float = 15000.0,
    total_estimated_cost: float = 13000.0,
    travel_pace: str = "Balanced",
    interests: Optional[List[str]] = None,
    weather_condition: str = "Partly Cloudy",
    hotel_name: str = "Standard Hotel",
    itinerary_days: Optional[List[Dict[str, Any]]] = None,
    recommendations_list: Optional[List[Dict[str, Any]]] = None,
    **kwargs: Any,
) -> int:
    """Save an itinerary and its schedule/recommendations atomically.

    Unknown costs and coordinates remain NULL instead of being silently changed
    to zero. Legacy ``origin`` and ``duration_days`` keyword aliases are supported.
    """
    if "origin" in kwargs and (not starting_location or starting_location == "Bengaluru"):
        starting_location = kwargs["origin"]
    if "duration_days" in kwargs and number_of_days is None:
        number_of_days = kwargs["duration_days"]

    start_str = _as_date_string(start_date, "start_date")
    end_str = _as_date_string(end_date, "end_date")
    start_obj = date.fromisoformat(start_str)
    end_obj = date.fromisoformat(end_str)
    if end_obj < start_obj:
        raise ValueError("end_date cannot be earlier than start_date")
    calculated_days = (end_obj - start_obj).days + 1
    if number_of_days is None:
        number_of_days = calculated_days
    if int(number_of_days) < 1:
        raise ValueError("number_of_days must be at least 1")
    if int(travelers) < 1:
        raise ValueError("travelers must be at least 1")
    if not title or not str(title).strip():
        raise ValueError("title is required")
    if not destination or not str(destination).strip():
        raise ValueError("destination is required")

    interests = interests if interests is not None else ["Nature"]
    itinerary_days = itinerary_days if itinerary_days is not None else []
    recommendations_list = recommendations_list if recommendations_list is not None else []

    conn = get_db_connection()
    try:
        with conn:
            cursor = conn.execute("""
                INSERT INTO itineraries (
                    user_name, title, starting_location, starting_latitude, starting_longitude,
                    destination, destination_latitude, destination_longitude,
                    start_date, end_date, number_of_days, travelers,
                    budget, total_estimated_cost, travel_pace, interests_json,
                    weather_condition, hotel_name
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                user_name or "Guest Explorer", str(title).strip(), starting_location or "Unknown",
                _optional_float(starting_latitude), _optional_float(starting_longitude),
                str(destination).strip(), _optional_float(destination_latitude),
                _optional_float(destination_longitude), start_str, end_str, int(number_of_days),
                int(travelers), _optional_float(budget) or 0.0,
                _optional_float(total_estimated_cost) or 0.0, travel_pace or "Balanced",
                json.dumps(interests, ensure_ascii=False), weather_condition, hotel_name,
            ))
            itinerary_id = int(cursor.lastrowid)

            for day in itinerary_days:
                day_num = int(day.get("day_number", 1))
                for item in day.get("items", []) or []:
                    activity_name = str(item.get("activity_name") or item.get("name") or "").strip()
                    if not activity_name:
                        continue
                    conn.execute("""
                        INSERT INTO itinerary_items (
                            itinerary_id, day_number, start_time, end_time,
                            activity_name, category, cost, travel_time_mins,
                            reason, latitude, longitude
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        itinerary_id, day_num, str(item.get("start_time") or ""),
                        str(item.get("end_time") or ""), activity_name,
                        item.get("category"), _optional_float(item.get("cost")),
                        int(item.get("travel_time_mins") or 0), item.get("reason"),
                        _optional_float(item.get("latitude")), _optional_float(item.get("longitude")),
                    ))

            for rec in recommendations_list[:10]:
                activity_name = str(rec.get("activity_name") or rec.get("name") or "").strip()
                if not activity_name:
                    continue
                reasons = rec.get("reasons")
                reason = reasons[0] if isinstance(reasons, list) and reasons else rec.get("reason", "Recommended")
                conn.execute("""
                    INSERT INTO recommendations (itinerary_id, activity_name, category, score, reason)
                    VALUES (?, ?, ?, ?, ?)
                """, (
                    itinerary_id, activity_name, rec.get("category"),
                    _optional_float(rec.get("score")), str(reason or "Recommended"),
                ))
        return itinerary_id
    finally:
        conn.close()


def get_previous_itineraries(limit: int = 15) -> List[Dict[str, Any]]:
    """Return recent saved itineraries for the history view."""
    limit = max(1, min(int(limit), 500))
    conn = get_db_connection()
    try:
        rows = conn.execute("""
            SELECT itinerary_id, title, destination, starting_location,
                   start_date, end_date, number_of_days, travelers, budget,
                   total_estimated_cost, travel_pace, hotel_name, created_at
            FROM itineraries ORDER BY created_at DESC, itinerary_id DESC LIMIT ?
        """, (limit,)).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def get_itinerary_details(itinerary_id: int) -> Optional[Dict[str, Any]]:
    """Return one saved itinerary, with its schedule grouped by day."""
    conn = get_db_connection()
    try:
        row = conn.execute(
            "SELECT * FROM itineraries WHERE itinerary_id = ?", (int(itinerary_id),)
        ).fetchone()
        if row is None:
            return None
        itinerary = dict(row)
        conn.execute("PRAGMA foreign_keys = ON")
        items = [dict(r) for r in conn.execute("""
            SELECT * FROM itinerary_items WHERE itinerary_id = ?
            ORDER BY day_number ASC, start_time ASC, item_id ASC
        """, (int(itinerary_id),)).fetchall()]
        recs = [dict(r) for r in conn.execute("""
            SELECT * FROM recommendations WHERE itinerary_id = ? ORDER BY rec_id ASC
        """, (int(itinerary_id),)).fetchall()]

        days: Dict[int, List[Dict[str, Any]]] = {}
        for item in items:
            days.setdefault(int(item["day_number"]), []).append(item)
        itinerary["days"] = [
            {"day_number": day_number, "items": day_items}
            for day_number, day_items in sorted(days.items())
        ]
        itinerary["recommendations"] = recs
        try:
            itinerary["interests"] = json.loads(itinerary.get("interests_json") or "[]")
        except (TypeError, json.JSONDecodeError):
            itinerary["interests"] = []
        return itinerary
    finally:
        conn.close()


def delete_itinerary(itinerary_id: int) -> bool:
    """Delete an itinerary; related items and recommendations cascade automatically."""
    conn = get_db_connection()
    try:
        with conn:
            cursor = conn.execute(
                "DELETE FROM itineraries WHERE itinerary_id = ?", (int(itinerary_id),)
            )
            return cursor.rowcount > 0
    finally:
        conn.close()
