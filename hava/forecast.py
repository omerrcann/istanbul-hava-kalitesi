"""Next-day city-wide PM10 forecast, evaluated honestly against simple baselines.

Target: tomorrow's city-wide daily mean PM10.
Inputs known by the evening of day t: PM10 and NO2 of the last 7 days, calendar,
and tomorrow's weather. Tomorrow's weather comes from the ERA5 archive here, i.e.
we assume a perfect one-day weather forecast. Real 24-hour forecasts are good but
not perfect, so the reported error is a slightly optimistic lower bound.

Evaluation uses a strict time split (train on the past, test on later years);
a random split would leak information because neighbouring days are similar.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

WEATHER_COLS = ["temp", "humidity", "precip", "wind", "pressure", "blh", "blh_min"]
FEATURE_LABELS = {
    "pm10_lag0": "Bugünün PM10'u",
    "pm10_lag1": "Dünün PM10'u",
    "pm10_mean7": "Son 7 gün PM10 ortalaması",
    "no2_lag0": "Bugünün NO₂'si",
    "w_wind": "Yarının rüzgârı",
    "w_precip": "Yarının yağışı",
    "w_blh": "Yarının sınır tabaka yüksekliği",
    "w_blh_min": "Yarının en düşük sınır tabakası",
    "w_temp": "Yarının sıcaklığı",
    "w_humidity": "Yarının nemi",
    "w_pressure": "Yarının basıncı",
    "doy_sin": "Mevsim (sin)",
    "doy_cos": "Mevsim (cos)",
    "weekday": "Haftanın günü",
    "wind_change": "Rüzgâr değişimi",
}


def make_features(pm10: pd.Series, no2: pd.Series, weather: pd.DataFrame) -> pd.DataFrame:
    """One row per forecast day d (the day being predicted), using only information
    available on day d-1 plus the weather of day d."""
    w = weather.set_index(pd.DatetimeIndex(weather["date"]))[WEATHER_COLS].asfreq("D")
    idx = pm10.index
    df = pd.DataFrame(index=idx)
    df["target"] = pm10
    prev = pm10.shift(1)  # "today" from the forecaster's point of view
    df["pm10_lag0"] = prev
    df["pm10_lag1"] = pm10.shift(2)
    df["pm10_mean7"] = prev.rolling(7, min_periods=5).mean()
    df["no2_lag0"] = no2.reindex(idx).shift(1)
    for c in WEATHER_COLS:
        df[f"w_{c}"] = w[c].reindex(idx)
    df["wind_change"] = df["w_wind"] - w["wind"].reindex(idx).shift(1)
    doy = idx.day_of_year
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    df["weekday"] = idx.day_of_week
    return df.dropna()


@dataclass
class ForecastReport:
    metrics: pd.DataFrame
    predictions: pd.DataFrame
    importance: pd.DataFrame
    train_period: tuple[str, str]
    test_period: tuple[str, str]


def _metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    exceed, pred_exceed = y > threshold, p > threshold
    hits = (exceed & pred_exceed).sum()
    return {
        "MAE": np.mean(np.abs(y - p)),
        "RMSE": np.sqrt(np.mean((y - p) ** 2)),
        # Of the days that really exceeded the WHO guideline, how many did we warn about?
        "yakalama_orani": hits / exceed.sum() if exceed.sum() else np.nan,
        # Of the warnings we gave, how many were right?
        "isabet_orani": hits / pred_exceed.sum() if pred_exceed.sum() else np.nan,
    }


def evaluate(features: pd.DataFrame, test_start: str = "2025-01-01", threshold: float = 45, seed: int = 0) -> ForecastReport:
    train = features[features.index < test_start]
    test = features[features.index >= test_start]
    X_cols = [c for c in features.columns if c != "target"]
    Xtr, ytr, Xte, yte = train[X_cols], train["target"], test[X_cols], test["target"].to_numpy()

    # Baselines
    preds = {"Dünle aynı (persistence)": test["pm10_lag0"].to_numpy()}
    clim = train.groupby(train.index.month)["target"].mean()
    preds["Ay ortalaması (klimatoloji)"] = test.index.month.map(clim).to_numpy()

    # Models are trained on log(PM10): the distribution is right-skewed and errors are multiplicative.
    ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))).fit(Xtr, np.log(ytr))
    preds["Ridge regresyon"] = np.exp(ridge.predict(Xte))
    gbm = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=30, l2_regularization=1.0, random_state=seed)
    gbm.fit(Xtr, np.log(ytr))
    preds["Gradient boosting"] = np.exp(gbm.predict(Xte))

    rows = []
    base_mae = None
    for name, p in preds.items():
        m = _metrics(yte, p, threshold)
        if base_mae is None:
            base_mae = m["MAE"]
        m["persistence'a_gore_iyilesme_%"] = (1 - m["MAE"] / base_mae) * 100
        rows.append({"model": name, **m})
    metrics = pd.DataFrame(rows).round(3)

    imp = permutation_importance(gbm, Xte, np.log(yte), n_repeats=10, random_state=seed, scoring="neg_mean_absolute_error")
    importance = (
        pd.DataFrame({"feature": X_cols, "importance": imp.importances_mean, "std": imp.importances_std})
        .assign(label=lambda d: d["feature"].map(FEATURE_LABELS).fillna(d["feature"]))
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    predictions = pd.DataFrame({"actual": yte, **{k: v for k, v in preds.items()}}, index=test.index)
    return ForecastReport(
        metrics=metrics,
        predictions=predictions.round(2),
        importance=importance.round(4),
        train_period=(str(train.index.min().date()), str(train.index.max().date())),
        test_period=(str(test.index.min().date()), str(test.index.max().date())),
    )
