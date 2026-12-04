"""SQLite storage for raw hourly data. Re-running a collection only adds what is missing."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS stations (
    station_id TEXT PRIMARY KEY,
    name       TEXT NOT NULL,
    district   TEXT,
    lat        REAL,
    lon        REAL
);
CREATE TABLE IF NOT EXISTS measurements (
    station_id TEXT NOT NULL REFERENCES stations(station_id),
    time       TEXT NOT NULL,          -- local time, ISO 'YYYY-MM-DD HH:MM:SS'
    pm10 REAL, no2 REAL, so2 REAL, o3 REAL, co REAL,
    aqi REAL, aqi_driver TEXT,
    PRIMARY KEY (station_id, time)
);
CREATE TABLE IF NOT EXISTS weather (
    time TEXT PRIMARY KEY,
    temperature_2m REAL, relative_humidity_2m REAL, precipitation REAL,
    wind_speed_10m REAL, wind_direction_10m REAL, surface_pressure REAL,
    boundary_layer_height REAL
);
"""


def connect(path: str | Path) -> sqlite3.Connection:
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    return conn


def _upsert(conn: sqlite3.Connection, table: str, df: pd.DataFrame) -> int:
    if df.empty:
        return 0
    df = df.copy()
    if "time" in df:
        df["time"] = pd.to_datetime(df["time"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    df = df.astype(object).where(df.notna(), None)
    cols = ", ".join(df.columns)
    marks = ", ".join("?" * len(df.columns))
    with conn:
        conn.executemany(f"INSERT OR REPLACE INTO {table} ({cols}) VALUES ({marks})", df.itertuples(index=False, name=None))
    return len(df)


def save_stations(conn, df: pd.DataFrame) -> int:
    return _upsert(conn, "stations", df)


def save_measurements(conn, df: pd.DataFrame) -> int:
    return _upsert(conn, "measurements", df)


def save_weather(conn, df: pd.DataFrame) -> int:
    return _upsert(conn, "weather", df)


def last_time(conn, station_id: str | None = None) -> pd.Timestamp | None:
    if station_id is None:
        row = conn.execute("SELECT MAX(time) FROM weather").fetchone()
    else:
        row = conn.execute("SELECT MAX(time) FROM measurements WHERE station_id = ?", (station_id,)).fetchone()
    return pd.Timestamp(row[0]) if row and row[0] else None


def load_stations(conn) -> pd.DataFrame:
    return pd.read_sql_query("SELECT * FROM stations ORDER BY name", conn)


def load_measurements(conn) -> pd.DataFrame:
    df = pd.read_sql_query("SELECT * FROM measurements", conn)
    df["time"] = pd.to_datetime(df["time"])
    return df


def load_weather(conn) -> pd.DataFrame:
    df = pd.read_sql_query("SELECT * FROM weather ORDER BY time", conn)
    df["time"] = pd.to_datetime(df["time"])
    return df
