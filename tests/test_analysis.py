"""Analysis and forecast checks on synthetic data with a known answer."""

import numpy as np
import pandas as pd
import pytest

from hava import analysis, forecast


def synthetic(seed=0, lockdown_drop=0.0):
    """Daily NO2 driven by wind and boundary-layer height, plus an optional lockdown drop."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", "2025-12-31", freq="D")
    n = len(dates)
    wind = rng.gamma(4, 3, n)
    blh = rng.lognormal(6.5, 0.4, n)
    precip = rng.exponential(1, n) * (rng.random(n) < 0.3)
    temp = 15 + 10 * np.sin(2 * np.pi * (dates.day_of_year - 110) / 365) + rng.normal(0, 2, n)
    humidity = rng.uniform(50, 90, n)
    log_no2 = 4.2 - 0.03 * wind - 0.4 * (np.log(blh) - 6.5) - 0.1 * (dates.day_of_week == 6) + rng.normal(0, 0.15, n)
    start, end = map(pd.Timestamp, analysis.LOCKDOWNS["2020 bahar kısıtlamaları"])
    log_no2 = log_no2 + np.where((dates >= start) & (dates <= end), np.log(1 - lockdown_drop), 0)
    weather = pd.DataFrame({"date": dates, "temp": temp, "humidity": humidity, "precip": precip, "wind": wind, "blh": blh, "blh_min": blh * 0.5, "pressure": 1013.0})
    return pd.Series(np.exp(log_no2), index=dates, name="no2"), weather


def test_city_daily_median_and_min_stations():
    dates = pd.to_datetime(["2024-01-01"] * 3 + ["2024-01-02"] * 2)
    daily = pd.DataFrame({"station_id": ["a", "b", "c", "a", "b"], "date": dates, "pm10": [10, 50, 20, 30, 40]})
    s = analysis.city_daily(daily, ["a", "b", "c"], "pm10", min_stations=3)
    assert s.loc["2024-01-01"] == 20 and np.isnan(s.loc["2024-01-02"])


def test_weather_model_recovers_wind_effect():
    no2, weather = synthetic()
    df = analysis.merge_weather(no2, weather)
    _, table = analysis.weather_model(df, "no2")
    wind = table.set_index("term").loc["Rüzgâr hızı"]
    assert wind["effect_pct"] == pytest.approx((np.exp(-0.03) - 1) * 100, abs=0.3)
    assert wind["lower_pct"] < wind["effect_pct"] < wind["upper_pct"]
    blh = table.set_index("term").loc["Sınır tabaka yüksekliği"]
    assert blh["effect_pct"] == pytest.approx((2 ** -0.4 - 1) * 100, abs=2)  # doubling BLH


def test_lockdown_effect_recovers_planted_drop_and_placebos_are_flat():
    no2, weather = synthetic(lockdown_drop=0.30)
    df = analysis.merge_weather(no2, weather)
    res = analysis.lockdown_effect(df, "no2", "2020 bahar kısıtlamaları")
    assert res.effect_pct == pytest.approx(-30, abs=6)
    assert res.lower_pct < -30 < res.upper_pct < 0  # the true drop is inside the interval, and it excludes 0
    assert (res.placebo["effect_pct"].abs() < 5).all()


@pytest.mark.parametrize("seed", range(5))
def test_lockdown_interval_does_not_invent_effects(seed):
    """With no real lockdown effect, the 95 % interval should (almost always) contain 0."""
    no2, weather = synthetic(seed=seed, lockdown_drop=0.0)
    res = analysis.lockdown_effect(analysis.merge_weather(no2, weather), "no2", "2020 bahar kısıtlamaları")
    assert res.lower_pct < 0 < res.upper_pct


def test_weekday_cycle_finds_sunday_dip():
    no2, _ = synthetic()
    w = analysis.weekday_cycle(no2).set_index("day")
    assert w.loc["Paz", "pct_vs_week"] < w.drop("Paz")["pct_vs_week"].min()


def test_forecast_beats_persistence_when_weather_matters():
    rng = np.random.default_rng(1)
    _, weather = synthetic()
    w = weather.set_index("date")
    # PM10 depends strongly on same-day wind, weakly on yesterday.
    noise = rng.normal(0, 0.1, len(w))
    log_pm = 3.6 - 0.05 * w["wind"].to_numpy() + noise
    pm10 = pd.Series(np.exp(log_pm), index=w.index)
    no2 = pm10 * 1.2
    feats = forecast.make_features(pm10, no2, weather)
    rep = forecast.evaluate(feats, test_start="2025-01-01")
    m = rep.metrics.set_index("model")
    assert m.loc["Ridge regresyon", "MAE"] < 0.7 * m.loc["Dünle aynı (persistence)", "MAE"]
    assert rep.importance.iloc[0]["feature"] == "w_wind"
    # No look-ahead: the feature for day d must be the target of day d-1.
    assert feats["pm10_lag0"].iloc[5] == pytest.approx(pm10.loc[feats.index[5] - pd.Timedelta(days=1)])
