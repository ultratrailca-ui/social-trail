"""Daily log of the resort's own snow report.

Two ways in, both writing the same rows (report_date, field, value, source):

* `parse_report_text(text)` – pulls the numbers out of the mountain report's
  visible text (the format seen on crystalmountainresort.com in Dec 2026).
  The page is rendered with JavaScript, so the daily job loads it with a
  headless browser (Playwright) before parsing. Check the resort's site
  terms before automating this, and keep it to once or twice a day.
* `manual_entry(...)` – type the numbers in yourself (CLI: `python -m engine.cli report`).

If the page layout changes, parsing raises instead of logging wrong numbers.
"""
from __future__ import annotations

import re
from datetime import date

import pandas as pd

REPORT_URL = "https://www.crystalmountainresort.com/the-mountain/mountain-report-and-webcams"
COLUMNS = ["report_date", "field", "value", "source"]

PATTERNS = {
    "base_season_total_in": r"Season Total:\s*(\d+(?:\.\d+)?)\"",
    "base_24h_in": r"Last 24 Hour:\s*(\d+(?:\.\d+)?)\"",
    "base_48h_in": r"Last 48 Hour:\s*(\d+(?:\.\d+)?)\"",
    "mid_today_in": r"(\d+(?:\.\d+)?)\"\s*\n\s*TODAY",
    "mid_2day_in": r"(\d+(?:\.\d+)?)\"\s*\n\s*2-DAY",
    "mid_3day_in": r"(\d+(?:\.\d+)?)\"\s*\n\s*3-DAY",
    "lifts_open": r"(\d+)\s*/\s*\d+\s*\n\s*OPEN LIFTS",
    "lifts_total": r"\d+\s*/\s*(\d+)\s*\n\s*OPEN LIFTS",
    "trails_open": r"(\d+)\s*/\s*\d+\s*\n\s*OPEN TRAILS",
    "trails_total": r"\d+\s*/\s*(\d+)\s*\n\s*OPEN TRAILS",
    "acres_open": r"(\d+)\s*/\s*\d+\s*\n\s*ACRES OF OPEN TERRAIN",
    "acres_total": r"\d+\s*/\s*(\d+)\s*\n\s*ACRES OF OPEN TERRAIN",
}
REQUIRED = ("base_season_total_in", "base_24h_in", "mid_today_in")


class ReportParseError(ValueError):
    pass


def parse_report_text(text: str, report_date: date) -> pd.DataFrame:
    rows = []
    for field, pat in PATTERNS.items():
        m = re.search(pat, text)
        if m:
            rows.append((report_date.isoformat(), field, float(m.group(1)), "resort_page"))
    found = {r[1] for r in rows}
    missing = [f for f in REQUIRED if f not in found]
    if missing:
        raise ReportParseError(f"Report layout changed? Missing: {', '.join(missing)}")
    # Base depth: the number right before "IN\nCM" in the weather panel.
    m = re.search(r"\n(\d+)\nIN\nCM", text)
    if m:
        rows.append((report_date.isoformat(), "base_depth_in", float(m.group(1)), "resort_page"))
    return pd.DataFrame(rows, columns=COLUMNS)


def manual_entry(report_date: date, **fields: float) -> pd.DataFrame:
    rows = [(report_date.isoformat(), k, float(v), "manual") for k, v in fields.items() if v is not None]
    return pd.DataFrame(rows, columns=COLUMNS)


def fetch_rendered_text() -> str:  # pragma: no cover - needs a browser
    """Load the report with a headless browser and return its visible text."""
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page()
        page.goto(REPORT_URL, wait_until="networkidle", timeout=60000)
        text = page.inner_text("main")
        b.close()
    return text
