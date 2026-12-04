import numpy as np
import pandas as pd

from hava import cleaning


def hourly(values, start="2024-01-01", station="s", col="pm10"):
    t = pd.date_range(start, periods=len(values), freq="h")
    return pd.DataFrame({"station_id": station, "time": t, col: values})


def test_flatline_flags_only_long_runs():
    s = pd.Series([1, 2, 5, 5, 5, 5, 5, 5, 3, 3, 3])
    assert cleaning.flag_flatlines(s).tolist() == [False, False, True, True, True, True, True, True, False, False, False]


def test_clean_hourly_rules_and_report():
    values = [10.0, -3.0, 2000.0] + [7.0] * 6 + [12.0] * 15  # 24 hours
    cleaned, report = cleaning.clean_hourly(hourly(values))
    s = cleaned["pm10"]
    assert s.iloc[0] == 10 and np.isnan(s.iloc[1]) and np.isnan(s.iloc[2])  # range rule
    assert s.iloc[3:9].isna().all()  # flatline of 6
    r = report.set_index("pollutant").loc["pm10"]
    assert (r["out_of_range"], r["flatline"]) == (2, 6 + 15)  # the 15 x 12.0 is a flatline too


def test_clean_hourly_makes_gaps_explicit():
    df = hourly([1.0, 2.0, 3.0]).drop(index=1)
    cleaned, _ = cleaning.clean_hourly(df)
    assert len(cleaned) >= 3 and np.isnan(cleaned.loc[1, "pm10"])


def test_daily_mean_requires_18_hours():
    rng = np.random.default_rng(0)
    day1 = rng.uniform(10, 20, 24)
    day2 = np.r_[rng.uniform(10, 20, 17), [np.nan] * 7]  # only 17 valid hours
    df = hourly(np.r_[day1, day2])
    daily = cleaning.daily_means(df)
    assert daily.loc[0, "pm10"] == round(day1.mean(), 2)
    assert np.isnan(daily.loc[1, "pm10"])


def test_daily_weather_vector_mean_direction():
    t = pd.date_range("2024-01-01", periods=2, freq="h")
    w = pd.DataFrame(
        {
            "time": t,
            "temperature_2m": [1, 3],
            "relative_humidity_2m": [80, 90],
            "precipitation": [0.5, 1.0],
            "wind_speed_10m": [10, 10],
            "wind_direction_10m": [350, 10],
            "surface_pressure": [1010, 1012],
            "boundary_layer_height": [300, 500],
        }
    )
    d = cleaning.daily_weather(w).iloc[0]
    assert d["precip"] == 1.5 and d["temp"] == 2 and d["blh_min"] == 300
    assert min(d["wind_dir"], 360 - d["wind_dir"]) < 1  # ~0°, not 180°
