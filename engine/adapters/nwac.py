"""NWAC weather-station observations (Crystal Base, Campbell Basin, Summit).

NWAC asks people not to scrape its data portal, and its API is for approved
users only. So:

* `NwacApiAdapter`     – real client, used once you have a token from
                         forecasters@nwac.us. The endpoint path and field
                         names are placeholders until NWAC sends API docs;
                         only `_request` and `_to_rows` should need editing.
* `NwacSampleAdapter`  – SAMPLE DATA. Deterministic, made-up values so the
                         pipeline runs end to end. Every row it returns is
                         tagged source="nwac_sample" and is never used for
                         bias statistics (see bias.py).
* `NwacPackageBackfill`– one-off historical backfill through the unofficial
                         `nwac` package (github.com/jakesherman/nwac), if you
                         install it and it is acceptable to NWAC for your use.

All three return the same long frame:
    source, station, site, obs_time, var, value, qc
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests

from ..config import SITES

COLUMNS = ["source", "station", "site", "obs_time", "var", "value", "qc"]
# Variables we expect from every station (names are ours, mapped from NWAC's).
VARS = ["temperature_2m", "relative_humidity_2m", "snow_depth_in", "new_snow_24h_in",
        "precip_1h_in", "wind_speed_mph", "wind_gust_mph", "wind_dir_deg"]


class NwacApiAdapter:
    """Placeholder client for NWAC's approved-user API."""
    # PLACEHOLDER: replace with the base URL from NWAC's API documentation.
    BASE_URL = os.environ.get("NWAC_API_URL", "https://api.nwac.us/v1")

    def __init__(self, token: str | None = None, session: requests.Session | None = None):
        self.token = token or os.environ.get("NWAC_API_TOKEN")
        if not self.token:
            raise RuntimeError("NWAC_API_TOKEN is not set; use NwacSampleAdapter until access is granted.")
        self.http = session or requests.Session()

    def _request(self, station: str, start: datetime, end: datetime) -> list[dict]:
        # PLACEHOLDER path and params; adjust to NWAC's documented API.
        r = self.http.get(f"{self.BASE_URL}/stations/{station}/observations",
                          params={"start": start.isoformat(), "end": end.isoformat()},
                          headers={"Authorization": f"Bearer {self.token}"}, timeout=30)
        r.raise_for_status()
        return r.json().get("observations", [])

    # PLACEHOLDER field mapping: NWAC name -> our var name.
    FIELD_MAP = {"air_temp_f": "temperature_2m", "rh": "relative_humidity_2m",
                 "snow_depth_in": "snow_depth_in", "snow_24h_in": "new_snow_24h_in",
                 "precip_in": "precip_1h_in", "wind_speed_avg_mph": "wind_speed_mph",
                 "wind_speed_max_mph": "wind_gust_mph", "wind_dir_deg": "wind_dir_deg"}

    def _to_rows(self, site_key: str, station: str, recs: list[dict]) -> list[tuple]:
        rows = []
        for rec in recs:
            t = rec.get("time") or rec.get("datetime")
            for src, var in self.FIELD_MAP.items():
                if rec.get(src) is not None:
                    rows.append(("nwac", station, site_key, t, var, float(rec[src]), "raw"))
        return rows

    def fetch(self, start: datetime, end: datetime) -> pd.DataFrame:
        rows = []
        for s in SITES.values():
            rows += self._to_rows(s.key, s.nwac_station, self._request(s.nwac_station, start, end))
        return pd.DataFrame(rows, columns=COLUMNS)


class NwacSampleAdapter:
    """SAMPLE DATA ONLY. Plausible synthetic station values for wiring tests."""
    source = "nwac_sample"

    def __init__(self, seed: int = 7):
        self.seed = seed

    def fetch(self, start: datetime, end: datetime) -> pd.DataFrame:
        hours = pd.date_range(pd.Timestamp(start).floor("h"), pd.Timestamp(end).floor("h"), freq="h")
        rows = []
        for i, s in enumerate(SITES.values()):
            rng = np.random.default_rng(self.seed + i)
            base_t = 30 - (s.elev_ft - 4540) * 3.5 / 1000  # ~3.5 °F per 1000 ft
            depth = 40.0 + (s.elev_ft - 4540) / 100
            for t in hours:
                diurnal = 3 * np.sin((t.hour - 9) / 24 * 2 * np.pi)
                temp = base_t + diurnal + rng.normal(0, 1.2)
                snow1h = max(0.0, rng.normal(0.05, 0.12))
                depth += snow1h * 0.8
                vals = {"temperature_2m": temp, "relative_humidity_2m": min(100, 80 + rng.normal(0, 8)),
                        "snow_depth_in": depth, "precip_1h_in": snow1h / 12,
                        "wind_speed_mph": abs(rng.normal(8 + s.elev_ft / 1000, 4)),
                        "wind_gust_mph": abs(rng.normal(15 + s.elev_ft / 500, 6)),
                        "wind_dir_deg": float(rng.uniform(180, 300))}
                for var, v in vals.items():
                    rows.append((self.source, s.nwac_station, s.key, t.isoformat(), var, round(float(v), 2), "sample"))
        return pd.DataFrame(rows, columns=COLUMNS)


class NwacPackageBackfill:
    """Historical backfill via the unofficial `nwac` package (optional)."""

    def __init__(self):
        try:
            import nwac  # noqa: F401  (github.com/jakesherman/nwac)
        except ImportError as e:  # pragma: no cover - optional dependency
            raise RuntimeError("Install the `nwac` package to use backfill: "
                               "pip install git+https://github.com/jakesherman/nwac") from e
        import nwac
        self.nwac = nwac

    def fetch(self, start: datetime, end: datetime) -> pd.DataFrame:  # pragma: no cover
        # The package's call signature may change; keep the mapping in one place.
        frames = []
        for s in SITES.values():
            df = self.nwac.get_data(station=s.nwac_station, start=start, end=end)
            df = df.rename(columns=NwacApiAdapter.FIELD_MAP)
            long = df.reset_index().melt(id_vars=df.index.name or "index", var_name="var", value_name="value")
            long = long[long["var"].isin(VARS)]
            long.columns = ["obs_time", "var", "value"]
            long.insert(0, "site", s.key)
            long.insert(0, "station", s.nwac_station)
            long.insert(0, "source", "nwac")
            long["qc"] = "raw"
            frames.append(long[COLUMNS])
        return pd.concat(frames, ignore_index=True)


def make_nwac_adapter():
    """Real API if a token is configured, otherwise labeled sample data."""
    if os.environ.get("NWAC_API_TOKEN"):
        return NwacApiAdapter()
    return NwacSampleAdapter()


def recent_window(now: datetime, hours: int = 6) -> tuple[datetime, datetime]:
    return now - timedelta(hours=hours), now
