"""Small command-line helpers.

    python -m engine.cli report --fetch                 # parse today's resort report (headless browser)
    python -m engine.cli report --base-24h 16 --season 93 --mid-today 16 ...   # or type it in
    python -m engine.cli bias                           # print the current bias table
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta

from .adapters import resort
from .config import EngineSettings
from .store import Store


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report", help="log today's resort snow report")
    r.add_argument("--fetch", action="store_true")
    r.add_argument("--date", default=date.today().isoformat())
    for f in ("base-24h", "base-48h", "season", "base-depth", "mid-today", "mid-2day", "mid-3day"):
        r.add_argument(f"--{f}", type=float)
    sub.add_parser("bias", help="show the current bias table")
    ap.add_argument("--data", default="data")
    a = ap.parse_args()
    store = Store(a.data)

    if a.cmd == "report":
        d = date.fromisoformat(a.date)
        if a.fetch:
            df = resort.parse_report_text(resort.fetch_rendered_text(), d)
        else:
            df = resort.manual_entry(d, base_24h_in=a.base_24h, base_48h_in=a.base_48h,
                                     base_season_total_in=a.season, base_depth_in=a.base_depth,
                                     mid_today_in=a.mid_today, mid_2day_in=a.mid_2day, mid_3day_in=a.mid_3day)
        store.append("resort_reports", df)
        print(df.to_string(index=False))
    elif a.cmd == "bias":
        p = store.root / "bias_latest.csv"
        print(p.read_text() if p.exists() else "No bias table yet (needs logged forecasts + real observations).")


if __name__ == "__main__":
    main()
