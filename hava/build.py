"""Raw SQLite -> small parquet files that the analysis and the dashboard read.

The raw hourly database (~1.5 M rows) stays local; the dashboard only needs
daily means, hourly profiles and station metadata, which are a few MB.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from . import cleaning, storage
from .sources import SELECTED_STATIONS

log = logging.getLogger(__name__)


def hourly_profiles(hourly: pd.DataFrame) -> pd.DataFrame:
    """Mean concentration by station, day type (hafta içi / hafta sonu) and hour of day."""
    h = hourly.assign(hour=hourly["time"].dt.hour, day_type=(hourly["time"].dt.day_of_week >= 5).map({True: "hafta sonu", False: "hafta içi"}))
    cols = [p for p in cleaning.POLLUTANTS if p in h]
    return h.groupby(["station_id", "day_type", "hour"])[cols].mean().round(2).reset_index()


def build_all(db_path: str | Path, out_dir: str | Path) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    conn = storage.connect(db_path)

    stations = storage.load_stations(conn)
    stations = stations[stations["name"].isin(SELECTED_STATIONS) & ~stations["name"].isin(cleaning.EXCLUDED_STATIONS)]
    raw = storage.load_measurements(conn)
    raw = raw[raw["station_id"].isin(stations["station_id"])]
    log.info("Loaded %d hourly rows from %d stations", len(raw), raw["station_id"].nunique())

    hourly, qc = cleaning.clean_hourly(raw)
    daily = cleaning.daily_means(hourly)
    cov = cleaning.coverage(daily, daily["date"].min(), daily["date"].max()).add_prefix("coverage_")
    stations = stations.merge(cov, left_on="station_id", right_index=True, how="left")

    weather = cleaning.daily_weather(storage.load_weather(conn))
    profiles = hourly_profiles(hourly)

    paths = {
        "stations": out_dir / "stations.parquet",
        "daily": out_dir / "daily.parquet",
        "weather": out_dir / "weather_daily.parquet",
        "profiles": out_dir / "hourly_profiles.parquet",
        "qc": out_dir / "quality_report.parquet",
    }
    stations.to_parquet(paths["stations"], index=False)
    daily.to_parquet(paths["daily"], index=False)
    weather.to_parquet(paths["weather"], index=False)
    profiles.to_parquet(paths["profiles"], index=False)
    qc.to_parquet(paths["qc"], index=False)
    for name, p in paths.items():
        log.info("%-9s %s (%.0f KB)", name, p, p.stat().st_size / 1024)
    return paths
