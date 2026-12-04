from datetime import date

from hava import sources


def test_parse_stations():
    raw = [
        {"Id": "a", "Name": "Kadıköy ", "Adress": "İstanbul / Kadıköy - Turkey", "Location": "POINT (29.03 40.99)"},
        {"Id": "b", "Name": "Beylikdüzü", "Adress": "İstanbul - Beylikdüzü", "Location": "POINT (28.61 40.97)"},
    ]
    df = sources.parse_stations(raw)
    assert df.to_dict("records") == [
        {"station_id": "a", "name": "Kadıköy", "district": "Kadıköy", "lon": 29.03, "lat": 40.99},
        {"station_id": "b", "name": "Beylikdüzü", "district": "Beylikdüzü", "lon": 28.61, "lat": 40.97},
    ]


def test_parse_measurements():
    raw = [
        {
            "ReadTime": "2026-11-01T00:00:00",
            "Concentration": {"PM10": 28.5, "SO2": 3.0, "O3": 27.3, "NO2": 12.3, "CO": None},
            "AQI": {"AQIIndex": 25.0, "ContaminantParameter": "PM10"},
        }
    ]
    df = sources.parse_measurements(raw, "a")
    row = df.iloc[0]
    assert str(row["time"]) == "2026-11-01 00:00:00"
    assert (row["pm10"], row["no2"], row["aqi"], row["aqi_driver"]) == (28.5, 12.3, 25.0, "PM10")
    assert row.isna()["co"]
    assert sources.parse_measurements([], "a").empty


def test_month_chunks_cover_range_without_gaps():
    chunks = sources.month_chunks(date(2020, 1, 1), date(2020, 8, 15), 3)
    assert chunks == [
        (date(2020, 1, 1), date(2020, 4, 1)),
        (date(2020, 4, 1), date(2020, 7, 1)),
        (date(2020, 7, 1), date(2020, 8, 15)),
    ]
    assert sources.month_chunks(date(2020, 11, 1), date(2021, 2, 1), 1)[-1] == (date(2021, 1, 1), date(2021, 2, 1))


def test_selected_stations():
    assert len(sources.SELECTED_STATIONS) == 10
