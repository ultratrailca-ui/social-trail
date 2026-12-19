"""Append-only archive of forecasts and observations.

Rows are kept as daily gzipped CSV partitions:  data/<table>/YYYY/MM/DD.csv.gz
That layout diffs cleanly in git, can live on a `data` branch, and can be moved
to S3/R2 later by swapping this one class. Writes are idempotent: re-running an
hour replaces rows with the same primary key instead of duplicating them.
"""
from __future__ import annotations

import os
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

KEYS = {
    "forecasts": ["run_time", "model", "site", "valid_time", "var"],
    "ensembles": ["run_time", "model", "site", "valid_time", "var", "stat"],
    "observations": ["source", "station", "obs_time", "var"],
    "resort_reports": ["report_date", "field"],
}
EMPTY_COLUMNS = {
    "forecasts": ["run_time", "model", "site", "valid_time", "lead_h", "var", "value"],
    "ensembles": ["run_time", "model", "site", "valid_time", "lead_h", "var", "stat", "value"],
    "observations": ["source", "station", "site", "obs_time", "var", "value", "qc"],
    "resort_reports": ["report_date", "field", "value", "source"],
}
DATE_COL = {
    "forecasts": "run_time",
    "ensembles": "run_time",
    "observations": "obs_time",
    "resort_reports": "report_date",
}


class Store:
    def __init__(self, root: str | os.PathLike = "data"):
        self.root = Path(root)

    def _path(self, table: str, day: date) -> Path:
        return self.root / table / f"{day:%Y}" / f"{day:%m}" / f"{day:%d}.csv.gz"

    def append(self, table: str, df: pd.DataFrame) -> int:
        """Merge rows into their daily partitions. Returns rows written."""
        if df is None or df.empty:
            return 0
        keys = KEYS[table]
        df = df.copy()
        dcol = DATE_COL[table]
        df["_day"] = pd.to_datetime(df[dcol]).dt.date
        n = 0
        for day, part in df.groupby("_day"):
            part = part.drop(columns="_day")
            p = self._path(table, day)
            p.parent.mkdir(parents=True, exist_ok=True)
            if p.exists():
                old = pd.read_csv(p)
                part = pd.concat([old, part.astype(old.dtypes.to_dict(), errors="ignore")])
            part = part.drop_duplicates(subset=keys, keep="last").sort_values(keys)
            part.to_csv(p, index=False, compression="gzip")
            n += len(part)
        return n

    def read(self, table: str, start: date | datetime, end: date | datetime) -> pd.DataFrame:
        start_d = start.date() if isinstance(start, datetime) else start
        end_d = end.date() if isinstance(end, datetime) else end
        frames = []
        d = start_d
        while d <= end_d:
            p = self._path(table, d)
            if p.exists():
                frames.append(pd.read_csv(p))
            d += timedelta(days=1)
        if not frames:
            return pd.DataFrame(columns=EMPTY_COLUMNS[table])
        return pd.concat(frames, ignore_index=True)

    def days_of_archive(self, table: str = "forecasts") -> int:
        base = self.root / table
        return len(list(base.glob("*/*/*.csv.gz"))) if base.exists() else 0

    # Small key/value state (e.g. last stored fingerprint per model) kept as JSON.
    def state_path(self) -> Path:
        return self.root / "state.json"
