"""Command line.

    python -m hava collect [--start 2020-01-01] [--end YYYY-MM-DD] [--stations "Kadıköy,Aksaray"]
    python -m hava build        # clean + aggregate into data/*.parquet for the dashboard
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date, timedelta

from . import sources, storage

DB = "data/raw.db"
log = logging.getLogger("hava")


def cmd_collect(args) -> int:
    client = sources.Client(delay=args.delay)
    conn = storage.connect(args.db)
    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end) if args.end else date.today()

    stations = sources.fetch_stations(client)
    storage.save_stations(conn, stations)
    wanted = {s.strip() for s in args.stations.split(",")} if args.stations else set(sources.SELECTED_STATIONS)
    stations = stations[stations["name"].isin(wanted)]
    log.info("%d stations, %s → %s", len(stations), start, end)

    for i, st in enumerate(stations.itertuples(), 1):
        last = storage.last_time(conn, st.station_id)
        s = max(start, (last + timedelta(hours=1)).date()) if last is not None else start
        if s >= end:
            log.info("[%d/%d] %s up to date", i, len(stations), st.name)
            continue
        df = sources.fetch_measurements(client, st.station_id, s, end)
        n = storage.save_measurements(conn, df)
        log.info("[%d/%d] %s: %d rows (%s → %s)", i, len(stations), st.name, n, s, end)

    last_w = storage.last_time(conn)
    ws = max(start, last_w.date()) if last_w is not None else start
    we = min(end, date.today()) - timedelta(days=1)
    if ws <= we:
        # One request per year keeps responses small.
        y = ws
        while y <= we:
            ye = min(date(y.year, 12, 31), we)
            storage.save_weather(conn, sources.fetch_weather(client, y, ye))
            log.info("weather %s → %s", y, ye)
            y = ye + timedelta(days=1)
    return 0


def cmd_build(args) -> int:
    from .build import build_all

    build_all(args.db, args.out)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="hava")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect", help="download raw hourly data into SQLite")
    c.add_argument("--start", default="2020-01-01")
    c.add_argument("--end", default=None, help="exclusive; default today")
    c.add_argument("--stations", default=None, help="comma separated station names (default: the 10 selected stations)")
    c.add_argument("--delay", type=float, default=1.0)
    c.add_argument("--db", default=DB)
    c.set_defaults(func=cmd_collect)
    b = sub.add_parser("build", help="clean and aggregate into parquet files")
    b.add_argument("--db", default=DB)
    b.add_argument("--out", default="data")
    b.set_defaults(func=cmd_build)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
