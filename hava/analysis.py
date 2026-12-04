"""Analysis on daily data: rankings, cycles, guideline exceedances, weather effects
and a weather-adjusted estimate of the COVID-19 lockdown effect."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

# WHO 2021 air quality guidelines (µg/m³). Daily = 24-hour mean, annual = yearly mean.
WHO_DAILY = {"pm10": 45, "no2": 25, "so2": 40}
WHO_ANNUAL = {"pm10": 15, "no2": 10}
# Turkish / EU limit value for PM10: daily mean 50 µg/m³, allowed on at most 35 days a year.
LIMIT_DAILY_PM10 = 50
LIMIT_DAYS_PM10 = 35

UNITS = {"pm10": "µg/m³", "no2": "µg/m³", "so2": "µg/m³", "o3": "µg/m³", "co": "µg/m³"}
LABELS = {"pm10": "PM10", "no2": "NO₂", "so2": "SO₂", "o3": "O₃", "co": "CO"}
MONTHS_TR = ["Oca", "Şub", "Mar", "Nis", "May", "Haz", "Tem", "Ağu", "Eyl", "Eki", "Kas", "Ara"]
WEEKDAYS_TR = ["Pzt", "Sal", "Çar", "Per", "Cum", "Cmt", "Paz"]

# COVID-19 restriction periods in Turkey used as natural experiments.
LOCKDOWNS = {
    "2020 bahar kısıtlamaları": ("2020-03-16", "2020-05-31"),
    "2021 tam kapanma": ("2021-04-29", "2021-05-16"),
}
# Years treated as "normal" for the counterfactual model (after restrictions ended).
REFERENCE_START = "2022-01-01"


def good_stations(stations: pd.DataFrame, pollutant: str, min_coverage: float = 0.5) -> list[str]:
    col = f"coverage_{pollutant}"
    if col not in stations:
        return []
    return stations.loc[stations[col] >= min_coverage, "station_id"].tolist()


def city_daily(daily: pd.DataFrame, station_ids: list[str], pollutant: str, min_stations: int = 3) -> pd.Series:
    """City-wide daily value = median across stations (robust to one broken sensor).
    Days with fewer than ``min_stations`` reporting stations are left missing."""
    sub = daily[daily["station_id"].isin(station_ids)].pivot(index="date", columns="station_id", values=pollutant)
    med = sub.median(axis=1).where(sub.notna().sum(axis=1) >= min_stations)
    med.index = pd.DatetimeIndex(med.index)
    return med.asfreq("D").rename(pollutant)


def station_ranking(daily: pd.DataFrame, stations: pd.DataFrame, pollutant: str, min_coverage: float = 0.5) -> pd.DataFrame:
    ids = good_stations(stations, pollutant, min_coverage)
    sub = daily[daily["station_id"].isin(ids)]
    g = sub.groupby("station_id")[pollutant]
    out = pd.DataFrame({"mean": g.mean(), "median": g.median(), "p95": g.quantile(0.95), "days": g.count()})
    if pollutant in WHO_DAILY:
        out["who_exceed_share"] = sub.assign(x=sub[pollutant] > WHO_DAILY[pollutant]).groupby("station_id")["x"].mean()
    out = out.join(stations.set_index("station_id")[["name", "district", "lat", "lon"]])
    return out.round(3).sort_values("mean", ascending=False).reset_index()


def monthly_cycle(city: pd.Series) -> pd.DataFrame:
    """Mean by calendar month with a 95 % CI. The CI uses one value per (year, month),
    because consecutive days are strongly correlated and are not independent samples."""
    monthly = city.groupby([city.index.year, city.index.month]).mean().dropna()
    g = monthly.groupby(level=1)
    mean, sd, n = g.mean(), g.std(ddof=1), g.count()
    half = stats.t.ppf(0.975, (n - 1).clip(lower=1)) * sd / np.sqrt(n)
    return pd.DataFrame({"month": MONTHS_TR, "mean": mean.values, "lower": (mean - half).values, "upper": (mean + half).values, "years": n.values}).round(2)


def weekday_cycle(city: pd.Series) -> pd.DataFrame:
    """Each day relative to the mean of its own week, so seasons and trends cancel out."""
    s = city.dropna()
    week = s.groupby(s.index.to_period("W")).transform("mean")
    rel = (s / week - 1) * 100
    g = rel.groupby(s.index.day_of_week)
    return pd.DataFrame({"day": WEEKDAYS_TR, "pct_vs_week": g.mean().values, "se": (g.std() / np.sqrt(g.count())).values}).round(2)


def yearly_exceedance(daily: pd.DataFrame, stations: pd.DataFrame, pollutant: str, threshold: float, min_coverage: float = 0.5) -> pd.DataFrame:
    """Days above ``threshold`` per station and year (only station-years with >= 75 % valid days)."""
    ids = good_stations(stations, pollutant, min_coverage)
    sub = daily[daily["station_id"].isin(ids)].dropna(subset=[pollutant]).assign(year=lambda d: d["date"].dt.year)
    g = sub.groupby(["station_id", "year"])[pollutant]
    out = pd.DataFrame({"valid_days": g.count(), "exceed_days": g.apply(lambda s: int((s > threshold).sum())), "annual_mean": g.mean().round(1)})
    out = out[out["valid_days"] >= 0.75 * 365]
    return out.reset_index().merge(stations[["station_id", "name"]], on="station_id")


# --- weather ------------------------------------------------------------------------------

def merge_weather(city: pd.Series, weather: pd.DataFrame) -> pd.DataFrame:
    w = weather.set_index(pd.DatetimeIndex(weather["date"])).drop(columns="date")
    df = w.join(city, how="inner").dropna(subset=[city.name])
    df["month"] = df.index.month
    df["weekday"] = df.index.day_of_week
    df["t"] = (df.index - pd.Timestamp("2020-01-01")).days / 365.25
    return df


def binned_effect(df: pd.DataFrame, pollutant: str, var: str, bins: int = 8) -> pd.DataFrame:
    """Median pollutant level in quantile bins of a weather variable."""
    q = pd.qcut(df[var], bins, duplicates="drop")
    g = df.groupby(q, observed=True)[pollutant]
    return pd.DataFrame({"x": [iv.mid for iv in g.median().index], "median": g.median().values, "q25": g.quantile(0.25).values, "q75": g.quantile(0.75).values, "n": g.count().values}).round(2)


WEATHER_FORMULA = "np.log({y}) ~ wind + np.log1p(precip) + np.log(blh) + temp + humidity + C(month) + C(weekday) + t"
WEATHER_TERMS = {
    "wind": ("Rüzgâr hızı", "+1 km/s"),
    "np.log1p(precip)": ("Yağış", "yağış ×2"),
    "np.log(blh)": ("Sınır tabaka yüksekliği", "yükseklik ×2"),
    "temp": ("Sıcaklık", "+1 °C"),
    "humidity": ("Nem", "+1 puan"),
    "t": ("Uzun dönem eğilim", "+1 yıl"),
}


def weather_model(df: pd.DataFrame, pollutant: str):
    """OLS on log concentration with weather, season and weekday controls.

    Standard errors are HAC (Newey–West, 7 lags) because daily residuals are
    autocorrelated; ordinary OLS standard errors would be too small.
    Returns (fitted model, tidy table of effects as % change).
    """
    data = df[df[pollutant] > 0].dropna()
    model = smf.ols(WEATHER_FORMULA.format(y=pollutant), data=data).fit(cov_type="HAC", cov_kwds={"maxlags": 7})
    rows = []
    for term, (label, unit) in WEATHER_TERMS.items():
        b, se = model.params[term], model.bse[term]
        scale = np.log(2) if term.startswith("np.log") else 1.0  # log-log terms: effect of doubling
        pct = lambda v: (np.exp(v * scale) - 1) * 100  # noqa: E731
        rows.append({"term": label, "change": unit, "effect_pct": pct(b), "lower_pct": pct(b - 1.96 * se), "upper_pct": pct(b + 1.96 * se), "p_value": model.pvalues[term]})
    return model, pd.DataFrame(rows).round(3)


# --- lockdown natural experiment ------------------------------------------------------------

@dataclass
class LockdownResult:
    name: str
    start: pd.Timestamp
    end: pd.Timestamp
    effect_pct: float
    lower_pct: float
    upper_pct: float
    n_days: int
    observed: pd.Series
    expected: pd.Series
    placebo: pd.DataFrame


def _block_bootstrap_mean(x: np.ndarray, block: int = 7, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95 % CI of the mean of an autocorrelated series via the moving-block bootstrap."""
    rng = np.random.default_rng(seed)
    n = len(x)
    block = min(block, n)
    starts = np.arange(n - block + 1)
    k = int(np.ceil(n / block))
    means = np.array([np.concatenate([x[s : s + block] for s in rng.choice(starts, k)])[:n].mean() for _ in range(n_boot)])
    return tuple(np.percentile(means, [2.5, 97.5]))


def _fit_reference(df: pd.DataFrame, pollutant: str, exclude_year: int | None = None):
    ref = df[df.index >= REFERENCE_START]
    if exclude_year is not None:
        ref = ref[ref.index.year != exclude_year]
    ref = ref[ref[pollutant] > 0].dropna()
    return smf.ols(WEATHER_FORMULA.format(y=pollutant), data=ref).fit()


def lockdown_effect(df: pd.DataFrame, pollutant: str, name: str) -> LockdownResult:
    """How much lower was the pollutant than the weather would predict?

    1. Fit the weather model on "normal" years only (2022 onwards).
    2. Predict what the level would have been during the lockdown, given that
       period's actual weather, season and weekdays (the counterfactual).
    3. Effect = mean log residual -> % difference. The 95 % interval combines a
       block bootstrap of the period's residuals with the spread of the placebos.
    Placebo check: the same calendar window in each normal year, predicted by a
    model fitted without that year, should show an effect near zero.
    """
    start, end = map(pd.Timestamp, LOCKDOWNS[name])
    model = _fit_reference(df, pollutant)
    period = df.loc[start:end].dropna()
    period = period[period[pollutant] > 0]
    pred = model.predict(period)
    resid = (np.log(period[pollutant]) - pred).to_numpy()
    lo, hi = _block_bootstrap_mean(resid)
    pct = lambda v: (np.exp(v) - 1) * 100  # noqa: E731

    placebo = []
    for year in sorted(set(df.index.year[df.index >= REFERENCE_START])):
        a, b = start.replace(year=year), end.replace(year=year)
        win = df.loc[a:b].dropna()
        win = win[win[pollutant] > 0]
        if len(win) < 0.8 * len(period):
            continue
        m = _fit_reference(df, pollutant, exclude_year=year)
        r = np.log(win[pollutant]) - m.predict(win)
        placebo.append({"year": year, "log_effect": r.mean(), "effect_pct": round(pct(r.mean()), 2), "n_days": len(win)})
    placebo = pd.DataFrame(placebo)

    # Uncertainty has two parts: day-to-day noise inside the period (bootstrap) and
    # how wrong the counterfactual can be for a whole window in an ordinary year
    # (spread of the placebo effects). Using only the first would make the interval
    # far too narrow: with no real effect it would still "find" one most of the time.
    est = resid.mean()
    se_boot = (hi - lo) / (2 * 1.96)
    if len(placebo) >= 3:
        se = np.sqrt(se_boot**2 + placebo["log_effect"].var(ddof=1))
        crit = stats.t.ppf(0.975, len(placebo) - 1)
    else:
        se, crit = se_boot, 1.96
    lo, hi = est - crit * se, est + crit * se

    return LockdownResult(
        name=name,
        start=start,
        end=end,
        effect_pct=round(pct(est), 2),
        lower_pct=round(pct(lo), 2),
        upper_pct=round(pct(hi), 2),
        n_days=len(period),
        observed=period[pollutant],
        expected=np.exp(pred).rename("expected"),
        placebo=placebo.drop(columns="log_effect", errors="ignore"),
    )
