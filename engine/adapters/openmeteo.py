"""Forecast inputs through Open-Meteo (free, no key; fine for prototyping).

Each model is fetched for each site at that site's elevation. Open-Meteo
downscales temperature to the requested elevation but NOT snowfall or
precipitation, which come from the model grid cell. Correcting that per
elevation is the engine's job, not this adapter's.

Swap point: any class with `fetch_deterministic(site, models, now)` and
`fetch_ensemble(site, models, now)` returning the same long-format frames can
replace this one (e.g. a direct HRRR/NBM GRIB reader from the AWS archive).
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import requests

from ..config import ENSEMBLE_VARS, HOURLY_VARS, TZ, Model, Site, keep_lead

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ENSEMBLE_URL = "https://ensemble-api.open-meteo.com/v1/ensemble"
UNITS = dict(temperature_unit="fahrenheit", wind_speed_unit="mph",
             precipitation_unit="inch", timezone=TZ)
M_TO_FT = 3.28084


class OpenMeteoAdapter:
    def __init__(self, session: requests.Session | None = None, timeout: int = 30):
        self.http = session or requests.Session()
        self.timeout = timeout

    def _get(self, url: str, params: dict) -> dict:
        r = self.http.get(url, params=params, timeout=self.timeout)
        r.raise_for_status()
        j = r.json()
        if j.get("error"):
            raise RuntimeError(j.get("reason", "Open-Meteo error"))
        return j

    def fetch_deterministic(self, site: Site, models: list[Model], run_time: datetime) -> pd.DataFrame:
        """Long frame: run_time, model, site, valid_time, lead_h, var, value."""
        params = dict(latitude=site.lat, longitude=site.lon, elevation=site.elev_m,
                      hourly=",".join(HOURLY_VARS), models=",".join(m.openmeteo_id for m in models),
                      forecast_hours=max(m.max_lead_h for m in models), **UNITS)
        j = self._get(FORECAST_URL, params)
        return parse_deterministic(j, site, models, run_time)

    def fetch_ensemble(self, site: Site, models: list[Model], run_time: datetime) -> pd.DataFrame:
        """Ensemble members reduced to quantiles per hour.

        Hourly quantiles cannot be summed into storm totals, so we also keep
        per-member running totals at each lead ("cum_" vars) and store their
        quantiles. Storm-total ranges come from those.
        """
        frames = []
        for m in models:
            params = dict(latitude=site.lat, longitude=site.lon, elevation=site.elev_m,
                          hourly=",".join(ENSEMBLE_VARS), models=m.openmeteo_id,
                          forecast_hours=m.max_lead_h, **UNITS)
            j = self._get(ENSEMBLE_URL, params)
            frames.append(parse_ensemble(j, site, m, run_time))
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _lead_hours(times: pd.Series, run_time: datetime) -> np.ndarray:
    rt = pd.Timestamp(run_time).tz_localize(None) if pd.Timestamp(run_time).tzinfo else pd.Timestamp(run_time)
    return ((pd.to_datetime(times) - rt) / pd.Timedelta(hours=1)).to_numpy()


def parse_deterministic(j: dict, site: Site, models: list[Model], run_time: datetime) -> pd.DataFrame:
    h = j["hourly"]
    times = pd.Series(h["time"])
    lead = _lead_hours(times, run_time)
    rows = []
    for m in models:
        for var in HOURLY_VARS:
            vals = h.get(f"{var}_{m.openmeteo_id}") or (h.get(var) if len(models) == 1 else None)
            if vals is None:
                continue
            arr = np.array([np.nan if v is None else v for v in vals], dtype=float)
            if var in ("freezing_level_height", "visibility"):
                arr = arr * M_TO_FT  # Open-Meteo returns meters for these
            ok = ~np.isnan(arr) & (lead >= 0) & (lead <= m.max_lead_h)
            for t, L, v in zip(times[ok], lead[ok], arr[ok]):
                if keep_lead(int(round(L))):
                    rows.append((run_time.isoformat(), m.key, site.key, t, int(round(L)), var, round(float(v), 3)))
    return pd.DataFrame(rows, columns=["run_time", "model", "site", "valid_time", "lead_h", "var", "value"])


def parse_ensemble(j: dict, site: Site, m: Model, run_time: datetime) -> pd.DataFrame:
    h = j["hourly"]
    times = pd.Series(h["time"])
    lead = _lead_hours(times, run_time)
    rows = []
    stats = {"p10": 0.10, "p25": 0.25, "p50": 0.50, "p75": 0.75, "p90": 0.90}
    for var in ENSEMBLE_VARS:
        keys = [k for k in h if k == var or k.startswith(var + "_member")]
        if not keys:
            continue
        M = np.array([[np.nan if v is None else v for v in h[k]] for k in keys], dtype=float)  # members x time
        series = {var: M}
        if var in ("snowfall", "precipitation"):
            fut = np.where(lead >= 0, np.nan_to_num(M), 0.0)
            series["cum_" + var] = np.cumsum(fut, axis=1)
        for name, mat in series.items():
            q = {s: np.nanquantile(mat, p, axis=0) for s, p in stats.items()}
            q["mean"] = np.nanmean(mat, axis=0)
            if name.startswith("cum_"):
                # store probability of exceeding a few totals, too
                for thr in (1, 3, 6, 9, 12, 18, 24, 36):
                    q[f"pge{thr}"] = (mat >= thr).mean(axis=0)
            for i, (t, L) in enumerate(zip(times, lead)):
                if L < 0 or not keep_lead(int(round(L))):
                    continue
                for s, arr in q.items():
                    v = arr[i]
                    if not np.isnan(v):
                        rows.append((run_time.isoformat(), m.key, site.key, t, int(round(L)), name, s, round(float(v), 3)))
    return pd.DataFrame(rows, columns=["run_time", "model", "site", "valid_time", "lead_h", "var", "stat", "value"])
