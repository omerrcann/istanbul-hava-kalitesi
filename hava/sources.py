"""Clients for the two public data sources.

* İBB Hava Kalitesi API (https://api.ibb.gov.tr/havakalitesi) – hourly station
  measurements, published under the İBB Açık Veri Lisansı.
* Open-Meteo historical archive (https://open-meteo.com) – hourly weather (ERA5),
  free for non-commercial use, CC BY 4.0.
"""

from __future__ import annotations

import logging
import re
import time
from datetime import date, datetime, timedelta

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

log = logging.getLogger(__name__)

IBB_BASE = "https://api.ibb.gov.tr/havakalitesi/OpenDataPortalHandler"
METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
POLLUTANTS = ("PM10", "NO2", "SO2", "O3", "CO")
WEATHER_VARS = (
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "surface_pressure",
    "boundary_layer_height",
)
# Ten stations chosen for complete PM10 + NO2 records since 2020 and a spread of
# location types (city centre, traffic, residential, suburban, clean coastal reference).
SELECTED_STATIONS = [
    "Aksaray", "Beşiktaş", "Bağcılar", "Alibeyköy", "Avcılar",
    "Arnavutköy", "Kumköy", "Kadıköy", "Ümraniye 1", "Kartal",
]
# Istanbul's historic peninsula; one point is enough for city-wide weather.
CITY_LAT, CITY_LON = 41.02, 28.97


def _session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = "istanbul-hava-kalitesi/0.1 (educational data analysis)"
    retry = Retry(total=4, backoff_factor=2, status_forcelist=(429, 502, 503, 504), allowed_methods=("GET",))
    s.mount("https://", HTTPAdapter(max_retries=retry))
    return s


class Client:
    """Polite HTTP client: at least ``delay`` seconds between requests."""

    def __init__(self, delay: float = 1.0, session: requests.Session | None = None):
        self.delay = delay
        self.session = session or _session()
        self._last = 0.0

    def get_json(self, url: str, params: dict | None = None, timeout: float = 120):
        wait = self.delay - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()
        resp = self.session.get(url, params=params, timeout=timeout)
        resp.raise_for_status()
        return resp.json()


# --- İBB --------------------------------------------------------------------------------

_POINT = re.compile(r"POINT \(([-\d.]+) ([-\d.]+)\)")


def parse_stations(raw: list[dict]) -> pd.DataFrame:
    """Station list -> id, name, district, lat, lon."""
    rows = []
    for s in raw:
        m = _POINT.search(s.get("Location") or "")
        address = s.get("Adress") or ""
        district = re.split(r"[/\-]", address.replace("İstanbul", "").replace("Turkey", ""))
        district = next((p.strip() for p in district if p.strip()), None)
        rows.append(
            {
                "station_id": s["Id"],
                "name": s["Name"].strip(),
                "district": district,
                "lon": float(m.group(1)) if m else None,
                "lat": float(m.group(2)) if m else None,
            }
        )
    return pd.DataFrame(rows)


def fetch_stations(client: Client) -> pd.DataFrame:
    return parse_stations(client.get_json(f"{IBB_BASE}/GetAQIStations"))


def parse_measurements(raw: list[dict], station_id: str) -> pd.DataFrame:
    """API rows -> one row per hour with pollutant concentrations (µg/m³) and the official AQI."""
    rows = []
    for r in raw:
        conc = r.get("Concentration") or {}
        aqi = r.get("AQI") or {}
        row = {"station_id": station_id, "time": r["ReadTime"]}
        row.update({p.lower(): conc.get(p) for p in POLLUTANTS})
        row["aqi"] = aqi.get("AQIIndex")
        row["aqi_driver"] = aqi.get("ContaminantParameter")
        rows.append(row)
    cols = ["station_id", "time", *[p.lower() for p in POLLUTANTS], "aqi", "aqi_driver"]
    df = pd.DataFrame(rows, columns=cols)
    df["time"] = pd.to_datetime(df["time"])
    return df


def _ibb_date(d: date | datetime) -> str:
    return f"{d:%d.%m.%Y} 00:00:00"


def month_chunks(start: date, end: date, months: int = 3) -> list[tuple[date, date]]:
    """[start, end) split into windows of ``months`` (the API rejects ranges of ~1 year)."""
    chunks, cur = [], date(start.year, start.month, 1) if start.day == 1 else start
    while cur < end:
        y, m = divmod(cur.month - 1 + months, 12)
        nxt = min(date(cur.year + y, m + 1, 1), end)
        chunks.append((cur, nxt))
        cur = nxt
    return chunks


def fetch_measurements(client: Client, station_id: str, start: date, end: date) -> pd.DataFrame:
    """Hourly data for one station in [start, end). Falls back to 1-month windows on server errors."""
    frames = []
    for a, b in month_chunks(start, end, 3):
        try:
            raw = client.get_json(f"{IBB_BASE}/GetAQIByStationId", {"StationId": station_id, "StartDate": _ibb_date(a), "EndDate": _ibb_date(b)})
            frames.append(parse_measurements(raw or [], station_id))
        except requests.HTTPError:
            log.warning("Window %s–%s failed for %s; retrying month by month", a, b, station_id)
            for c, d in month_chunks(a, b, 1):
                try:
                    raw = client.get_json(f"{IBB_BASE}/GetAQIByStationId", {"StationId": station_id, "StartDate": _ibb_date(c), "EndDate": _ibb_date(d)})
                    frames.append(parse_measurements(raw or [], station_id))
                except requests.HTTPError as exc:
                    log.error("Skipping %s %s–%s: %s", station_id, c, d, exc)
    if not frames:
        return parse_measurements([], station_id)
    df = pd.concat(frames, ignore_index=True)
    # Windows share their boundary hour; keep [start, end) only and drop the overlap.
    df = df[(df["time"] >= pd.Timestamp(start)) & (df["time"] < pd.Timestamp(end))]
    return df.drop_duplicates(subset=["station_id", "time"]).reset_index(drop=True)


# --- Open-Meteo -------------------------------------------------------------------------

def fetch_weather(client: Client, start: date, end: date) -> pd.DataFrame:
    """Hourly weather in local time for [start, end]."""
    data = client.get_json(
        METEO_URL,
        {
            "latitude": CITY_LAT,
            "longitude": CITY_LON,
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "hourly": ",".join(WEATHER_VARS),
            "timezone": "Europe/Istanbul",
        },
    )
    df = pd.DataFrame(data["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    return df


def yesterday() -> date:
    return date.today() - timedelta(days=1)
