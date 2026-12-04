"""Quality control for hourly sensor data and daily aggregation.

Rules (deliberately simple and explainable):
1. Physically impossible values (negative, or above a generous ceiling) -> missing.
2. "Flatline" runs: a sensor reporting the exact same value for >= 6 hours in a row
   is almost always stuck, not measuring -> missing.
3. A daily mean is only computed when >= 18 of 24 hours are valid (75 %, the
   coverage rule used in EU air-quality reporting); otherwise the day is missing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

POLLUTANTS = ["pm10", "no2", "so2", "o3", "co"]
# Generous upper bounds in µg/m³; real Istanbul peaks are far below these.
CEILING = {"pm10": 1000, "no2": 1000, "so2": 1000, "o3": 500, "co": 50_000}
FLATLINE_HOURS = 6
MIN_HOURS_PER_DAY = 18
EXCLUDED_STATIONS = {"Mobil"}  # a mobile unit that moves around the city


def flag_flatlines(s: pd.Series, min_run: int = FLATLINE_HOURS) -> pd.Series:
    """True for values that belong to a run of >= ``min_run`` identical consecutive readings."""
    run_id = (s != s.shift()).cumsum()
    run_len = s.groupby(run_id).transform("size")
    return s.notna() & (run_len >= min_run)


def clean_hourly(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (cleaned hourly data, per-rule counts of removed values).

    Expects one row per station and hour with pollutant columns. Each station is
    reindexed to a complete hourly grid so gaps become explicit NaNs.
    """
    report = []
    out = []
    for sid, g in df.sort_values("time").groupby("station_id", sort=False):
        g = g.drop_duplicates("time").set_index("time")
        full = pd.date_range(g.index.min().floor("D"), g.index.max().ceil("h"), freq="h")
        g = g.reindex(full)
        g["station_id"] = sid
        for p in POLLUTANTS:
            if p not in g:
                continue
            s = pd.to_numeric(g[p], errors="coerce")
            bad_range = (s < 0) | (s > CEILING[p])
            s = s.mask(bad_range)
            flat = flag_flatlines(s)
            s = s.mask(flat)
            g[p] = s
            report.append({"station_id": sid, "pollutant": p, "out_of_range": int(bad_range.sum()), "flatline": int(flat.sum()), "valid_hours": int(s.notna().sum()), "total_hours": len(s)})
        out.append(g.rename_axis("time").reset_index())
    cleaned = pd.concat(out, ignore_index=True) if out else df.iloc[0:0]
    return cleaned, pd.DataFrame(report)


def daily_means(hourly: pd.DataFrame, min_hours: int = MIN_HOURS_PER_DAY) -> pd.DataFrame:
    """Station-day means; a value is kept only when at least ``min_hours`` hours were valid."""
    h = hourly.assign(date=hourly["time"].dt.normalize())
    cols = [p for p in POLLUTANTS if p in h]
    grouped = h.groupby(["station_id", "date"])[cols]
    means = grouped.mean()
    counts = grouped.count()
    means = means.where(counts >= min_hours)
    return means.round(2).reset_index()


def coverage(daily: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Share of days with a valid daily mean, per station and pollutant, over [start, end]."""
    n_days = (end.normalize() - start.normalize()).days + 1
    cols = [p for p in POLLUTANTS if p in daily]
    return (daily.groupby("station_id")[cols].count() / n_days).round(3)


def daily_weather(hourly: pd.DataFrame) -> pd.DataFrame:
    """Daily weather summary. Wind direction is averaged as a vector, not as an angle
    (the mean of 350° and 10° is 0°, not 180°)."""
    w = hourly.assign(date=hourly["time"].dt.normalize())
    rad = np.deg2rad(w["wind_direction_10m"])
    w["_u"] = w["wind_speed_10m"] * np.sin(rad)
    w["_v"] = w["wind_speed_10m"] * np.cos(rad)
    g = w.groupby("date")
    out = pd.DataFrame(
        {
            "temp": g["temperature_2m"].mean(),
            "temp_min": g["temperature_2m"].min(),
            "humidity": g["relative_humidity_2m"].mean(),
            "precip": g["precipitation"].sum(),
            "wind": g["wind_speed_10m"].mean(),
            "pressure": g["surface_pressure"].mean(),
            "blh": g["boundary_layer_height"].mean(),
            "blh_min": g["boundary_layer_height"].min(),
        }
    )
    out["wind_dir"] = (np.rad2deg(np.arctan2(g["_u"].mean(), g["_v"].mean())) + 360) % 360
    return out.round(2).reset_index()
